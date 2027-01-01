//! OpenAI-compatible chat / text completions and embeddings.
use crate::body::Body;
use crate::*;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use ocak_engine::{EmbedInput, FinishReason, GenRequest, SamplerParams, ThinkingCfg};
use serde::Deserialize;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use uuid::Uuid;

#[derive(Debug, Deserialize)]
pub(crate) struct ChatReq {
    pub(crate) model: String,
    pub(crate) messages: Vec<Value>,
    #[serde(default)]
    pub(crate) stream: bool,
    #[serde(default, deserialize_with = "crate::body::limit")]
    pub(crate) max_tokens: Option<usize>,
    /// OpenAI's newer name for `max_tokens` (takes precedence).
    #[serde(default, deserialize_with = "crate::body::limit")]
    pub(crate) max_completion_tokens: Option<usize>,
    pub(crate) temperature: Option<f32>,
    pub(crate) top_p: Option<f32>,
    #[serde(default, deserialize_with = "crate::body::top_k")]
    pub(crate) top_k: Option<usize>,
    pub(crate) min_p: Option<f32>,
    pub(crate) repeat_penalty: Option<f32>,
    pub(crate) presence_penalty: Option<f32>,
    pub(crate) frequency_penalty: Option<f32>,
    /// A single string or a list of strings.
    #[serde(default, deserialize_with = "de_stop")]
    pub(crate) stop: Vec<String>,
    pub(crate) stream_options: Option<Value>,
    pub(crate) reasoning_max_tokens: Option<usize>,
    pub(crate) chat_template_kwargs: Option<Value>,
    /// `xhigh` / `high` / `low` / `off` for templates with a reasoning-effort switch (Qwen4); `off` also turns thinking off.
    pub(crate) reasoning_effort: Option<String>,
    pub(crate) response_format: Option<Value>,
    #[serde(default)]
    pub(crate) tools: Vec<Value>,
    pub(crate) tool_choice: Option<Value>,
    /// Makes sampled output reproducible (OpenAI `seed`).
    pub(crate) seed: Option<i64>,
    /// Number of completions to return (non-streaming only).
    pub(crate) n: Option<usize>,
    /// Return per-token log-probabilities (non-streaming only).
    #[serde(default)]
    pub(crate) logprobs: bool,
    pub(crate) top_logprobs: Option<usize>,
    /// `["text", "audio"]`: the reply is spoken too, as `audio: {"voice", "format"}` says (`crate::voice`).
    pub(crate) modalities: Option<Value>,
    pub(crate) audio: Option<Value>,
    #[serde(default, deserialize_with = "crate::body::logit_bias")]
    pub(crate) logit_bias: Vec<(u32, f32)>,
}

/// Maps a request seed to the sampler's (0 = random).
pub(crate) fn sampler_seed(seed: Option<i64>) -> u64 {
    seed.map(|s| (s as u64).max(1)).unwrap_or(0)
}

/// True when any message carries an image, audio or video part (OpenAI `image_url` / `input_image` / `input_audio`,
/// Anthropic `image`).
pub(crate) fn has_image_parts(messages: &[Value]) -> bool {
    fn any_image(content: &Value) -> bool {
        content.as_array().is_some_and(|parts| {
            parts
                .iter()
                .any(|p| crate::vision::is_media_part(p) || p.get("content").is_some_and(any_image))
        })
    }
    messages.iter().any(|m| m.get("content").is_some_and(any_image))
}

pub(crate) const IMAGE_UNSUPPORTED: &str =
    "this model takes no image or audio input: images need Qwen3-VL, Qwen3.5, Qwen4, Gemma 3, Gemma 4, Muse Glimmer, Inkling-2-Mini, Neutrino-2 or MiniCPM-o 5.5 with its mmproj in the same folder (audio: Gemma 4 E2B, E4B or 12B, or MiniCPM-o 5.5 with its audio encoder file); remove those parts or use a bridged model";

pub(crate) fn def_max_tok() -> usize {
    256
}

/// Error response in the OpenAI shape, `{"error": {"message", "type", "code"}}` (SDKs read
/// `error.message`).
pub(crate) fn oai_error(status: StatusCode, message: impl std::fmt::Display) -> Response {
    let ty = match status.as_u16() {
        401 | 403 => "authentication_error",
        404 => "not_found_error",
        429 => "rate_limit_error",
        400..=499 => "invalid_request_error",
        _ => "server_error",
    };
    (
        status,
        Json(json!({ "error": { "message": message.to_string(), "type": ty, "code": null } })),
    )
        .into_response()
}

pub(crate) fn de_stop<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<String>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Stop {
        One(String),
        Many(Vec<String>),
        None(()),
    }
    Ok(match Stop::deserialize(d)? {
        Stop::One(s) => vec![s],
        Stop::Many(v) => v,
        Stop::None(()) => Vec::new(),
    })
}

pub(crate) fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

pub(crate) fn build_sampler(st: &AppState, model_id: &str, req: &ChatReq) -> SamplerParams {
    let p = &st.presets;
    let f = |k: &str, d: f32| p.get(model_id, k).and_then(|s| s.parse().ok()).unwrap_or(d);
    SamplerParams {
        min_p: req.min_p.unwrap_or_else(|| f("min-p", 0.0)),
        repeat_penalty: req.repeat_penalty.unwrap_or_else(|| f("repeat-penalty", 1.0)),
        presence_penalty: req.presence_penalty.unwrap_or_else(|| f("presence-penalty", 0.0)),
        frequency_penalty: req.frequency_penalty.unwrap_or_else(|| f("frequency-penalty", 0.0)),
        seed: sampler_seed(req.seed),
        logit_bias: req.logit_bias.as_slice().into(),
        ..preset_sampler(st, model_id, req.temperature, req.top_p, req.top_k)
    }
}

/// Sampler settings from the model's preset, with the request's temperature / top_p / top_k on
/// top (shared by the OpenAI and Anthropic routes).
pub(crate) fn preset_sampler(
    st: &AppState,
    model_id: &str,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
) -> SamplerParams {
    let p = &st.presets;
    let f = |k: &str, d: f32| p.get(model_id, k).and_then(|s| s.parse().ok()).unwrap_or(d);
    let u = |k: &str, d: usize| p.get(model_id, k).and_then(|s| s.parse().ok()).unwrap_or(d);
    SamplerParams {
        temperature: temperature.unwrap_or_else(|| f("temp", 0.7)),
        top_p: top_p.unwrap_or_else(|| f("top-p", 0.95)),
        top_k: top_k.unwrap_or_else(|| u("top-k", 40)),
        min_p: f("min-p", 0.0),
        repeat_penalty: f("repeat-penalty", 1.0),
        presence_penalty: f("presence-penalty", 0.0),
        frequency_penalty: f("frequency-penalty", 0.0),
        ..Default::default()
    }
}

/// Request body for an upstream OpenAI-compatible server (llama-server bridge, fleet): every
/// field ocak understands is forwarded (they used to be dropped except model / messages /
/// max_tokens). Always non-streaming upstream; `upstream_chat_response` re-streams for clients
/// that asked for SSE.
pub(crate) fn upstream_chat_body(req: &ChatReq, model: &str) -> Value {
    upstream_chat_body_with(req, model, false)
}

/// As `upstream_chat_body`, optionally asking the upstream to stream (SSE) so tokens are relayed live.
pub(crate) fn upstream_chat_body_with(req: &ChatReq, model: &str, stream: bool) -> Value {
    let mut b = json!({ "model": model, "messages": req.messages, "stream": stream });
    let o = b.as_object_mut().unwrap();
    let mut put = |k: &str, v: Value| {
        if !v.is_null() {
            o.insert(k.to_string(), v);
        }
    };
    put("max_tokens", json!(req.max_completion_tokens.or(req.max_tokens)));
    put("temperature", json!(req.temperature));
    put("top_p", json!(req.top_p));
    put("top_k", json!(req.top_k));
    put("seed", json!(req.seed));
    put("n", json!(req.n));
    if stream {
        put("stream_options", json!(req.stream_options));
    }
    if req.logprobs {
        put("logprobs", json!(true));
        put("top_logprobs", json!(req.top_logprobs));
    }
    put("min_p", json!(req.min_p));
    put("repeat_penalty", json!(req.repeat_penalty));
    put("presence_penalty", json!(req.presence_penalty));
    put("frequency_penalty", json!(req.frequency_penalty));
    if !req.logit_bias.is_empty() {
        put(
            "logit_bias",
            req.logit_bias.iter().map(|(t, b)| (t.to_string(), json!(b))).collect(),
        );
    }
    if !req.stop.is_empty() {
        put("stop", json!(req.stop));
    }
    if !req.tools.is_empty() {
        put("tools", json!(req.tools));
    }
    put("tool_choice", json!(req.tool_choice));
    put("response_format", json!(req.response_format));
    put("chat_template_kwargs", json!(req.chat_template_kwargs));
    put("reasoning_effort", json!(req.reasoning_effort));
    put("modalities", json!(req.modalities));
    put("audio", json!(req.audio));
    b
}

fn include_usage_requested(req: &ChatReq) -> bool {
    req.stream_options
        .as_ref()
        .and_then(|o| o.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
}

/// Relays an upstream non-streaming chat completion: as JSON (with a JSON content type; it went
/// out as application/octet-stream before), or, when the client asked for `stream: true`, as an
/// SSE stream with the same content (one delta chunk, the finish chunk, usage if requested,
/// [DONE]) so streaming clients get the protocol they expect.
pub(crate) fn upstream_chat_response(code: u16, body: Vec<u8>, stream: bool, include_usage: bool) -> Response {
    let status = StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_GATEWAY);
    let parsed = serde_json::from_slice::<Value>(&body).ok();
    let (true, true, Some(v)) = (stream, status.is_success(), parsed) else {
        return (status, [(axum::http::header::CONTENT_TYPE, "application/json")], body).into_response();
    };
    let id = v
        .get("id")
        .cloned()
        .unwrap_or_else(|| json!(format!("chatcmpl-{}", Uuid::new_v4())));
    let model = v.get("model").cloned().unwrap_or(Value::Null);
    let created = v.get("created").cloned().unwrap_or_else(|| json!(unix_now()));
    let choice = v.pointer("/choices/0").cloned().unwrap_or(Value::Null);
    let msg = choice.get("message").cloned().unwrap_or_else(|| json!({}));
    let mut delta = json!({ "role": "assistant" });
    for k in ["content", "reasoning_content"] {
        if let Some(x) = msg.get(k).filter(|x| !x.is_null()) {
            delta[k] = x.clone();
        }
    }
    if let Some(Value::Array(calls)) = msg.get("tool_calls") {
        let calls: Vec<Value> = calls
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let mut c = c.clone();
                c["index"] = json!(i);
                c
            })
            .collect();
        delta["tool_calls"] = json!(calls);
    }
    let chunk = |delta: Value, fr: Value| {
        json!({ "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{ "index": 0, "delta": delta, "finish_reason": fr }] })
        .to_string()
    };
    let mut events = vec![
        chunk(delta, Value::Null),
        chunk(json!({}), choice.get("finish_reason").cloned().unwrap_or(json!("stop"))),
    ];
    if include_usage {
        if let Some(u) = v.get("usage") {
            events.push(
                json!({ "id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [], "usage": u })
                    .to_string(),
            );
        }
    }
    events.push("[DONE]".to_string());
    let stream = tokio_stream::iter(events.into_iter().map(|e| Ok::<_, Infallible>(Event::default().data(e))));
    Sse::new(stream).into_response()
}

pub(crate) async fn chat_completions(State(st): State<Arc<AppState>>, headers: HeaderMap, Body(mut req): Body<ChatReq>) -> Response {
    st.requests_total.fetch_add(1, Ordering::Relaxed);
    // Attached documents (PDF, DOCX, text) become text parts, for every model and route.
    let scan_pages = crate::documents::scan_pages(&st, &req.model);
    if let Err(e) = crate::documents::expand_documents_async(&mut req.messages, scan_pages).await {
        return oai_error(StatusCode::BAD_REQUEST, e);
    }
    if let Err(e) = st.voices.fill_in(&mut req.messages) {
        return oai_error(StatusCode::BAD_REQUEST, e);
    }
    if headers.get("x-ocak-tier").and_then(|v| v.to_str().ok()) == Some("fleet") || req.model.starts_with("fleet:") {
        let Ok(body) = serde_json::to_vec(&upstream_chat_body(&req, req.model.trim_start_matches("fleet:"))) else {
            return oai_error(StatusCode::BAD_REQUEST, "failed to serialize request");
        };
        return match st.mergen.forward_json("/v1/chat/completions", &body).await {
            Ok((code, b)) => upstream_chat_response(code, b, req.stream, include_usage_requested(&req)),
            Err(e) => oai_error(StatusCode::BAD_GATEWAY, e),
        };
    }

    let Some(entry) = st.find_model(&req.model) else {
        return oai_error(StatusCode::NOT_FOUND, format!("unknown model {}", req.model));
    };
    if let Some(e) = not_a_chat_model(&entry) {
        return oai_error(StatusCode::BAD_REQUEST, e);
    }

    if st.engine_kind(&entry) != "native-vulkan" {
        return match st.ensure_bridge(&entry).await {
            Ok(addr) => {
                let Ok(body) = serde_json::to_vec(&upstream_chat_body_with(&req, &entry.id, req.stream)) else {
                    return oai_error(StatusCode::BAD_REQUEST, "failed to serialize request");
                };
                if req.stream {
                    // Relay llama-server's own SSE as it is generated (token by token) instead of
                    // waiting for the whole reply and replaying it.
                    return match ocak_federation::bridges::http_post_stream(&addr, "/v1/chat/completions", "application/json", &body, &[])
                        .await
                    {
                        Ok(r) if (200..300).contains(&r.status) => {
                            let stream = tokio_stream::StreamExt::map(tokio_stream::wrappers::ReceiverStream::new(r.body), |c| {
                                c.map(axum::body::Bytes::from).map_err(std::io::Error::other)
                            });
                            Response::builder()
                                .status(StatusCode::OK)
                                .header(axum::http::header::CONTENT_TYPE, "text/event-stream")
                                .header(axum::http::header::CACHE_CONTROL, "no-cache")
                                .body(axum::body::Body::from_stream(stream))
                                .unwrap_or_else(|e| oai_error(StatusCode::INTERNAL_SERVER_ERROR, e))
                        }
                        Ok(mut r) => {
                            let mut err = Vec::new();
                            while let Some(Ok(part)) = r.body.recv().await {
                                err.extend(part);
                            }
                            upstream_chat_response(r.status, err, false, false)
                        }
                        Err(e) => oai_error(StatusCode::BAD_GATEWAY, e),
                    };
                }
                match ocak_federation::bridges::http_request(&addr, "POST", "/v1/chat/completions", "application/json", &body).await {
                    Ok((code, b)) => upstream_chat_response(code, b, req.stream, include_usage_requested(&req)),
                    Err(e) => oai_error(StatusCode::BAD_GATEWAY, e),
                }
            }
            Err(e) => oai_error(StatusCode::INTERNAL_SERVER_ERROR, e),
        };
    }

    // Request checks first: an invalid request must not load (and so swap out) a model before its 400.
    if req.messages.is_empty() {
        return oai_error(StatusCode::BAD_REQUEST, "messages must not be empty");
    }
    let n_choices = req.n.unwrap_or(1);
    if n_choices == 0 || n_choices > 16 {
        return oai_error(StatusCode::BAD_REQUEST, "n must be between 1 and 16");
    }
    if n_choices > 1 && req.stream {
        return oai_error(StatusCode::BAD_REQUEST, "n > 1 is not supported together with stream");
    }

    let top_lp = req.top_logprobs.unwrap_or(0);
    if top_lp > 20 {
        return oai_error(StatusCode::BAD_REQUEST, "top_logprobs must be at most 20");
    }
    let logprobs = req.logprobs.then_some(top_lp);
    if let Err(e) = crate::tools::check_stop_sequences(&req.stop) {
        return oai_error(StatusCode::BAD_REQUEST, e);
    }
    let tool_choice = match tools::ToolChoice::parse(req.tool_choice.as_ref()) {
        Ok(v) => v,
        Err(e) => return oai_error(StatusCode::BAD_REQUEST, e),
    };
    let all_tools = tools::extract_openai_tools(&req.tools);
    if let Err(e) = tool_choice.validate(&all_tools) {
        return oai_error(StatusCode::BAD_REQUEST, e);
    }
    let tool_defs = tool_choice.filter(all_tools);
    let has_tools = !tool_defs.is_empty();
    let response_format = match req.response_format.as_ref() {
        None => None,
        Some(rf) => match rf.get("type").and_then(Value::as_str) {
            Some(t @ ("text" | "json_object" | "json_schema")) => Some(t),
            _ => {
                return oai_error(
                    StatusCode::BAD_REQUEST,
                    "response_format.type must be text, json_object or json_schema",
                )
            }
        },
    };
    let json_mode = matches!(response_format, Some("json_object" | "json_schema"));
    // `response_format: {"type": "json_schema", "json_schema": {"schema": {...}}}` constrains the
    // output to the schema; a schema the compiler cannot express is a 400, not silently ignored.
    let json_schema = match req.response_format.as_ref().filter(|_| response_format == Some("json_schema")) {
        Some(rf) => match rf.pointer("/json_schema/schema") {
            Some(schema) => {
                // Compiling a schema (NFA -> DFA) is CPU work: off the async workers. The compiled DFA is cached, so
                // the engine's own compile for this request is a lookup.
                let schema = Arc::new(schema.clone());
                let s2 = Arc::clone(&schema);
                match tokio::task::spawn_blocking(move || ocak_tok::SchemaGrammar::new(&s2).map(|_| ())).await {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => return oai_error(StatusCode::BAD_REQUEST, format!("unsupported json_schema: {e}")),
                    Err(e) => return oai_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
                }
                Some(schema)
            }
            None => {
                return oai_error(
                    StatusCode::BAD_REQUEST,
                    "response_format json_schema needs a json_schema.schema object",
                )
            }
        },
        None => None,
    };
    let speaks = match crate::voice::wanted(req.modalities.as_ref(), req.audio.as_ref(), req.stream) {
        Ok(v) => v,
        Err(e) => return oai_error(StatusCode::BAD_REQUEST, e),
    };
    let voice_dir = st.voice_dir(&entry);
    if speaks.is_some() {
        let why = if voice_dir.is_none() {
            "this model has no voice: spoken replies need MiniCPM-o 5.5 with the folders `tts` and `token2wav-gguf` of its repository next to it"
        } else if n_choices > 1 {
            "a spoken reply cannot be combined with n > 1"
        } else if json_mode {
            "a spoken reply cannot be combined with response_format"
        } else {
            ""
        };
        if !why.is_empty() {
            return oai_error(StatusCode::BAD_REQUEST, why);
        }
    }
    if let Err((code, msg)) = st.check_media(&entry, &req.messages) {
        return oai_error(code, msg);
    }
    let (fam, multi_slot) = match st.ensure_native(&entry).await {
        Ok(m) => m,
        Err(e) => return oai_error(StatusCode::INTERNAL_SERVER_ERROR, e),
    };

    let images = if has_image_parts(&req.messages) {
        match st.prepare_images(&entry, &req.messages, false).await {
            Ok(v) => v,
            Err((code, msg)) => return oai_error(code, msg),
        }
    } else {
        Vec::new()
    };

    let voice = match speaks.zip(voice_dir) {
        Some((format, dir)) => match st.voices.get(&entry, dir, crate::voice::fast(req.audio.as_ref())).await {
            Ok(v) => Some((v, format)),
            Err(e) => return oai_error(StatusCode::INTERNAL_SERVER_ERROR, e),
        },
        None => None,
    };

    let sampler = build_sampler(&st, &entry.id, &req);
    let id = format!("chatcmpl-{}", Uuid::new_v4());
    let created = unix_now();
    let include_usage = req
        .stream_options
        .as_ref()
        .and_then(|o| o.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let model_id = entry.id.clone();
    let dialect = st.tool_dialect_for(&entry.id, fam, &entry.arch);
    let mut chat_msgs = tools::openai_to_chat(&req.messages, &tool_defs, dialect);
    tool_choice.instruct(&mut chat_msgs, &tool_defs);

    let effort = req
        .reasoning_effort
        .clone()
        .or_else(|| {
            req.chat_template_kwargs
                .as_ref()
                .and_then(|v| v.get("reasoning_effort"))
                .and_then(|v| v.as_str())
                .map(str::to_string)
        })
        .map(|e| if e == "none" { "off".to_string() } else { e })
        .filter(|e| matches!(e.as_str(), "xhigh" | "high" | "medium" | "low" | "off"));
    let enable_thinking = effort.as_deref() != Some("off")
        && req
            .chat_template_kwargs
            .as_ref()
            .and_then(|v| v.get("enable_thinking"))
            .and_then(|v| v.as_bool())
            .unwrap_or_else(|| effort.is_some() || st.thinks_by_default(&entry.id));
    // A forced call is enforced by prefilling the reply with the open call, which only works when the reply starts
    // with the answer: a template that opens `<think>` on request (Qwen3.5) renders in non-thinking mode instead.
    let think_on_request = fam == ocak_tok::TemplateFamily::ChatMl && st.template_opens_think(&model_id);
    let forced_call = has_tools && tool_choice.prefill_for(dialect).is_some();
    // Structured output answers directly too. Left at the start of a reply that thinks first, with `<think>` ruled out by
    // the grammar, models wrote blank lines or an empty object.
    // MiniCPM5 renders with its own template, but is a ChatML model all the same: MiniCPM5 2B never stopped thinking here.
    let chat_ml = fam == ocak_tok::TemplateFamily::ChatMl || dialect == tools::ToolDialect::MiniCpm5;
    let direct = (forced_call && think_on_request) || (json_mode && chat_ml && st.template_can_skip_think(&entry.id));
    // The voice was trained on replies that begin right away.
    let direct = direct || voice.is_some();
    let enable_thinking = enable_thinking && !direct || (tools::always_thinks(&entry.arch) && !json_mode);
    let mut prompt = st.render_prompt_effort(&entry.id, fam, &chat_msgs, enable_thinking, effort.as_deref());
    prompt = crate::vision::splice_tool_tags(&prompt);
    let vision_model = !images.is_empty() || st.takes_media(&entry);
    // Image markers counted as placeholders (one per image part), before they become marker text: a client's literal
    // "<|image_pad|>" is fenced text, not a marker, and must not fail the count.
    let n_image_markers = crate::vision::count_placeholders(&prompt);
    if vision_model {
        prompt = crate::vision::splice_markers(&prompt, st.marker_arch(&entry));
    }
    // A template that only thinks when asked (Qwen3.5) gets its reasoning block opened whenever thinking is on,
    // which is the default, as the model's own template would. Structured output (json_mode) answers directly.
    let think_opened = enable_thinking && !json_mode && think_on_request;
    if think_opened {
        prompt.push_str("<think>\n");
    }
    // A model's own Jinja template may already end the prompt inside an open `<think>` (DeepSeek-R1 distills).
    // A template that ends the prompt inside an open reasoning block: `<think>` (DeepSeek-R1 distills) or
    // Gemma 4's `<|channel>thought` (after a tool result with thinking on).
    let jinja_opened = fam == ocak_tok::TemplateFamily::Jinja
        && (prompt.trim_end().ends_with("<think>") || prompt.trim_end().ends_with("<|channel>thought"));
    let started_in_think = (fam == ocak_tok::TemplateFamily::Xing && enable_thinking) || think_opened || jinja_opened;
    // Muse Glimmer & OpenAI Harmony (gpt-oss): the reply is a series of addressed/channel messages; a prompt ending in `<|message|>` already opened one.
    let muse_opened = (dialect == tools::ToolDialect::Atem).then(|| prompt.trim_end().ends_with("<|message|>"));
    let harmony_opened = (dialect == tools::ToolDialect::Harmony).then(|| prompt.trim_end().ends_with("<|message|>"));
    // Forced tool_choice: prefill the reply with the open call when it starts with the answer.
    let call_prefix = if has_tools && !started_in_think {
        tool_choice.prefill_for(dialect).unwrap_or_default()
    } else {
        String::new()
    };
    // When a forced named Hermes tool has `strict: true`, constrain the arguments JSON with SchemaGrammar.
    let strict_schema = if !call_prefix.is_empty() && json_schema.is_none() {
        tools::strict_forced_schema(dialect, &tool_choice, &tool_defs)
    } else {
        None
    };
    let (json_mode, json_schema) = match strict_schema {
        Some(s) => (true, Some(s)),
        None => (json_mode, json_schema),
    };
    let forced_call = if call_prefix.is_empty() {
        tool_choice.forced_call(dialect, &tool_defs)
    } else {
        None
    };
    prompt.push_str(&call_prefix);
    // A forced tool call has nothing to say.
    let voice = voice.filter(|_| call_prefix.is_empty() && forced_call.is_none());
    if voice.is_some() {
        prompt.push_str("<|tts_bos|>");
    }
    let internal_stop = tools::forced_call_stop(dialect, &call_prefix, &req.stop);
    // From here on the prefill is reply text: it is prepended to the generated text before parsing.
    let call_prefix = tools::prefill_text(&call_prefix);
    if vision_model && n_image_markers != images.len() {
        return oai_error(
            StatusCode::BAD_REQUEST,
            "the number of media markers does not match the number of images and audio clips",
        );
    }
    let (mut spoken, hiddens) = match voice {
        Some((v, format)) => {
            let (s, h) = crate::voice::Spoken::start(&st, v, format, sampler.seed);
            (Some(s), Some(h))
        }
        None => (None, None),
    };
    // A forced call begins in the prompt or under a grammar.
    let call_tokens = st
        .call_tokens_for(&entry.id, dialect)
        .filter(|_| has_tools && call_prefix.is_empty() && forced_call.is_none());
    let marked = call_tokens.is_some();
    let greq = GenRequest {
        prompt: prompt.into(),
        parse_special: true,
        // No limit given: generate until EOS or the context window is full (as llama-server and
        // OpenAI do). A fixed default cut replies off mid-answer, and thinking models often spent
        // it all on reasoning and returned empty content.
        max_tokens: req.max_completion_tokens.or(req.max_tokens).unwrap_or(usize::MAX),
        sampler,
        stop: {
            let mut stop = req.stop;
            stop.extend(internal_stop.map(str::to_string));
            stop
        },
        json_mode,
        json_schema,
        forced_call,
        logprobs,
        thinking: req
            .reasoning_max_tokens
            .filter(|_| tools::reasoning_limit_applies(dialect, has_tools))
            .map(|m| ThinkingCfg { max_tokens: m }),
        images,
        hiddens,
        call_tokens,
    };

    if req.stream {
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(1024);
        let (tok_tx, mut tok_rx) = mpsc::channel::<String>(batch::TOKEN_CHANNEL_CAP);
        let (done_tx, done_rx) = tokio::sync::oneshot::channel();
        let (lp_tx, mut lp_rx) = mpsc::unbounded_channel::<ocak_engine::TokenLogprob>();
        let want_lp = logprobs.is_some();
        st.batcher.submit(
            Arc::clone(&st),
            batch::BatchJob {
                model_id: model_id.clone(),
                greq,
                token_tx: Some(tok_tx),
                lp_tx: want_lp.then_some(lp_tx),
                done_tx,
            },
        );
        tokio::spawn(async move {
            // Reasoning and text stream live. With tools, text stops streaming where a
            // `<tool_call>` tag starts (a possible tag start is held back); the calls are parsed
            // from the full text at the end.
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
            // The text of a spoken reply goes out as the transcript of its sound.
            let said = spoken.as_ref().map(|s| (s.id.clone(), s.expires_at));
            let text_chunk = |t: &str| match &said {
                Some((aid, _)) => audio_chunk(&id, created, &model_id, json!({ "id": aid, "transcript": t })),
                None => delta_chunk(&id, created, &model_id, false, t),
            };
            let mut voice_error = None;
            loop {
                let piece = tokio::select! {
                    p = tok_rx.recv() => match p { Some(p) => p, None => break },
                    s = next_sound(&mut spoken) => {
                        match s {
                            Some(Ok(data)) => {
                                let (aid, _) = said.as_ref().expect("a sound has an id");
                                let chunk = audio_chunk(&id, created, &model_id, json!({ "id": aid, "data": data }));
                                if tx.send(Ok(Event::default().data(chunk))).await.is_err() {
                                    return;
                                }
                            }
                            Some(Err(e)) => (voice_error, spoken) = (Some(e), None),
                            None => spoken = None,
                        }
                        continue;
                    }
                    _ = tx.closed() => return,
                };
                // Log-probabilities of the tokens decoded so far ride in their own chunk, ahead of
                // the text they belong to (a token's text can be held back by the stop filter).
                let mut lps = Vec::new();
                while let Ok(l) = lp_rx.try_recv() {
                    lps.push(l);
                }
                if !lps.is_empty()
                    && tx
                        .send(Ok(Event::default().data(logprob_chunk(&id, created, &model_id, &lps))))
                        .await
                        .is_err()
                {
                    return;
                }
                let (r_delta, c_delta) = splitter.push(&piece);
                let r_delta = tools::plain(&r_delta);
                let c_delta = gate.push(&c_delta);
                if !r_delta.is_empty() {
                    let chunk = delta_chunk(&id, created, &model_id, true, &r_delta);
                    if tx.send(Ok(Event::default().data(chunk))).await.is_err() {
                        return;
                    }
                }
                if !c_delta.is_empty() {
                    let chunk = text_chunk(&c_delta);
                    if tx.send(Ok(Event::default().data(chunk))).await.is_err() {
                        return;
                    }
                }
            }
            let mut lps = Vec::new();
            while let Ok(l) = lp_rx.try_recv() {
                lps.push(l);
            }
            let (r_tail, c_tail) = splitter.flush();
            let r_tail = tools::plain(&r_tail);
            let mut c_tail = gate.push(&c_tail);
            c_tail.push_str(&gate.flush());
            if !r_tail.is_empty() {
                let chunk = delta_chunk(&id, created, &model_id, true, &r_tail);
                let _ = tx.send(Ok(Event::default().data(chunk))).await;
            }
            if !c_tail.is_empty() {
                let chunk = text_chunk(&c_tail);
                let _ = tx.send(Ok(Event::default().data(chunk))).await;
            }
            // Watch the client while waiting: returning drops `done_rx`, which the batcher sees as
            // a cancelled request.
            let done = tokio::select! {
                d = done_rx => d,
                _ = tx.closed() => return,
            };
            if let Ok(Ok(gr)) = &done {
                if gr.finish_reason == FinishReason::Cancelled {
                    // Cancelled while the client is still connected (its token channel overflowed
                    // or the server is shutting down): do not present a cut-off reply as complete.
                    let err = json!({ "error": { "message": "generation was cancelled before it finished", "type": "server_error", "code": null } });
                    let _ = tx.send(Ok(Event::default().data(err.to_string()))).await;
                    let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                    return;
                }
            }
            let done = match done {
                Ok(Ok(mut gr)) => {
                    tools::finish_forced_call(&mut gr, internal_stop);
                    Ok(gr)
                }
                Ok(Err(e)) => Err(e),
                Err(_) => Err("generation failed or model swapped".to_string()),
            };
            if let Ok(gr) = done {
                let mut transcript = reasoning::split_reasoning(&gr.text, started_in_think).1;
                let mut finish_reason = json!(match gr.finish_reason {
                    FinishReason::Length => "length",
                    FinishReason::Stop | FinishReason::Cancelled => "stop",
                });
                if has_tools {
                    let (_, answer) = reasoning::split_reasoning(&format!("{call_prefix}{}", gr.text), started_in_think);
                    let (clean, calls) = tools::parse_reply_calls(&answer, marked, "call_", dialect, &tool_defs, gr.finish_reason);
                    // Text after the first tool call (or of a malformed one) was not streamed.
                    let rest = gate.unstreamed(&clean);
                    if !rest.is_empty() {
                        let c = text_chunk(rest);
                        let _ = tx.send(Ok(Event::default().data(c))).await;
                    }
                    transcript = clean;
                    if !calls.is_empty() {
                        let tc_json: Vec<Value> = calls
                            .iter()
                            .enumerate()
                            .map(|(idx, tc)| {
                                json!({
                                    "index": idx,
                                    "id": tc.id,
                                    "type": "function",
                                    "function": { "name": tc.name, "arguments": tc.arguments.to_string() }
                                })
                            })
                            .collect();
                        let tc_chunk = json!({
                            "id": id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{ "index": 0, "delta": { "tool_calls": tc_json }, "finish_reason": null }]
                        });
                        let _ = tx.send(Ok(Event::default().data(tc_chunk.to_string()))).await;
                        finish_reason = json!("tool_calls");
                    }
                }
                // The voice is behind the text.
                while spoken.is_some() {
                    let part = tokio::select! {
                        s = next_sound(&mut spoken) => s,
                        _ = tx.closed() => return,
                    };
                    match (part, &said) {
                        (Some(Ok(data)), Some((aid, _))) => {
                            let chunk = audio_chunk(&id, created, &model_id, json!({ "id": aid, "data": data }));
                            let _ = tx.send(Ok(Event::default().data(chunk))).await;
                        }
                        (Some(Err(e)), _) => (voice_error, spoken) = (Some(e), None),
                        _ => spoken = None,
                    }
                }
                if let Some(e) = voice_error {
                    let err =
                        json!({ "error": { "message": format!("speaking the reply failed: {e}"), "type": "server_error", "code": null } });
                    let _ = tx.send(Ok(Event::default().data(err.to_string()))).await;
                    let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                    return;
                }
                if let Some((aid, expires)) = &said {
                    st.voices.remember(aid, &transcript);
                    let chunk = audio_chunk(&id, created, &model_id, json!({ "id": aid, "expires_at": expires }));
                    let _ = tx.send(Ok(Event::default().data(chunk))).await;
                }
                // The batcher sends a request's last log-probabilities before it completes it.
                while let Ok(l) = lp_rx.try_recv() {
                    lps.push(l);
                }
                if !lps.is_empty() {
                    let _ = tx
                        .send(Ok(Event::default().data(logprob_chunk(&id, created, &model_id, &lps))))
                        .await;
                }
                let done_chunk = json!({
                    "id": id,
                    "object": "chat.completion.chunk",
                            "created": created,
                    "model": model_id,
                    "choices": [{ "index": 0, "delta": {}, "finish_reason": finish_reason }],
                    "timings": gr.timings
                });
                let _ = tx.send(Ok(Event::default().data(done_chunk.to_string()))).await;
                if include_usage {
                    // stream_options.include_usage: a final chunk with empty choices and usage.
                    let usage_chunk = json!({
                        "id": id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": gr.timings.prompt_n,
                            "completion_tokens": gr.timings.predicted_n,
                            "total_tokens": gr.timings.prompt_n + gr.timings.predicted_n,
                            "prompt_tokens_details": {
                                "cached_tokens": gr.timings.cache_n.min(gr.timings.prompt_n)
                            }
                        }
                    });
                    let _ = tx.send(Ok(Event::default().data(usage_chunk.to_string()))).await;
                }
                let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
            } else {
                let msg = done.err().unwrap_or_default();
                let err_chunk = json!({ "error": { "message": msg, "type": "server_error", "code": null } });
                let _ = tx.send(Ok(Event::default().data(err_chunk.to_string()))).await;
                let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
            }
        });
        return Sse::new(ReceiverStream::new(rx)).keep_alive(KeepAlive::default()).into_response();
    }

    let _ = multi_slot;
    // n completions run as concurrent requests (batched together on models that support it); each
    // gets its own sampler stream unless the caller pinned a seed, then seed + index.
    let mut receivers = Vec::with_capacity(n_choices);
    // With somewhere to send the text to, a request whose voice has begun is not started again after a lost GPU.
    let (text_tx, _text_rx) = mpsc::channel::<String>(batch::TOKEN_CHANNEL_CAP);
    let text_tx = spoken.is_some().then_some(text_tx);
    for i in 0..n_choices {
        let mut g = greq.clone();
        if i > 0 && g.sampler.seed != 0 {
            g.sampler.seed = g.sampler.seed.wrapping_add(i as u64).max(1);
        }
        let (done_tx, done_rx) = tokio::sync::oneshot::channel();
        st.batcher.submit(
            Arc::clone(&st),
            batch::BatchJob {
                model_id: model_id.clone(),
                greq: g,
                token_tx: text_tx.clone(),
                lp_tx: None,
                done_tx,
            },
        );
        receivers.push(done_rx);
    }
    // The voice ends when nobody can send it tokens any more.
    drop(greq);
    let mut results = Vec::with_capacity(n_choices);
    for rx in receivers {
        match rx.await {
            Ok(Ok(mut r)) => {
                tools::finish_forced_call(&mut r, internal_stop);
                results.push(r)
            }
            Ok(Err(e)) => return oai_error(StatusCode::INTERNAL_SERVER_ERROR, e),
            Err(e) => return oai_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        }
    }
    let build_choice = |index: usize, gr: &ocak_engine::GenResult| -> Value {
        let (reasoning_opt, answer_text) = reasoning::split_reasoning(&format!("{call_prefix}{}", gr.text), started_in_think);
        let (mut msg_obj, finish_reason) = if has_tools {
            let (clean, calls) = tools::parse_reply_calls(&answer_text, marked, "call_", dialect, &tool_defs, gr.finish_reason);
            if !calls.is_empty() {
                let tc_json: Vec<Value> = calls
                    .iter()
                    .map(|tc| {
                        json!({
                            "id": tc.id,
                            "type": "function",
                            "function": { "name": tc.name, "arguments": tc.arguments.to_string() }
                        })
                    })
                    .collect();
                let content_val = if clean.is_empty() { Value::Null } else { json!(clean) };
                (
                    json!({ "role": "assistant", "content": content_val, "tool_calls": tc_json }),
                    json!("tool_calls"),
                )
            } else {
                (
                    json!({ "role": "assistant", "content": tools::plain(&answer_text) }),
                    json!(match gr.finish_reason {
                        FinishReason::Length => "length",
                        FinishReason::Stop | FinishReason::Cancelled => "stop",
                    }),
                )
            }
        } else {
            (
                json!({ "role": "assistant", "content": answer_text }),
                json!(match gr.finish_reason {
                    FinishReason::Length => "length",
                    FinishReason::Stop | FinishReason::Cancelled => "stop",
                }),
            )
        };
        if let Some(r_txt) = reasoning_opt.map(|r| tools::plain(&r)) {
            if let Some(obj) = msg_obj.as_object_mut() {
                obj.insert("reasoning_content".into(), json!(r_txt));
            }
        }
        let mut choice = json!({ "index": index, "message": msg_obj, "finish_reason": finish_reason });
        if req.logprobs {
            let content = logprob_entries(&gr.logprobs);
            choice["logprobs"] = json!({ "content": content });
        }
        choice
    };
    let mut choices: Vec<Value> = results.iter().enumerate().map(|(i, gr)| build_choice(i, gr)).collect();
    if let Some(s) = spoken {
        let (aid, expires_at) = (s.id.clone(), s.expires_at);
        let data = match s.all().await {
            Ok(d) => d,
            Err(e) => return oai_error(StatusCode::INTERNAL_SERVER_ERROR, format!("speaking the reply failed: {e}")),
        };
        let msg = &mut choices[0]["message"];
        let text = msg["content"].take();
        let transcript = text.as_str().unwrap_or("");
        st.voices.remember(&aid, transcript);
        msg["audio"] = json!({ "id": aid, "expires_at": expires_at, "data": data, "transcript": transcript });
    }
    let gr = &results[0];
    let (prompt_n, completion_n) = (gr.timings.prompt_n, results.iter().map(|r| r.timings.predicted_n).sum::<usize>());
    Json(json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model_id,
        "choices": choices,
        "usage": {
            "prompt_tokens": prompt_n,
            "completion_tokens": completion_n,
            "total_tokens": prompt_n + completion_n,
            "prompt_tokens_details": {
                "cached_tokens": gr.timings.cache_n.min(prompt_n)
            }
        },
        "timings": gr.timings
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
pub(crate) struct EmbReq {
    pub(crate) model: String,
    pub(crate) input: Value,
    /// Keep only this many leading values (for models trained for that, such as Qwen3-Embedding).
    #[serde(default)]
    pub(crate) dimensions: Option<usize>,
    /// `float` (default) or `base64` (little-endian f32).
    #[serde(default)]
    pub(crate) encoding_format: Option<String>,
}

/// The `input` of an embeddings request: a string, a list of tokens, or an array of them.
fn embedding_inputs(input: Value) -> Result<Vec<EmbedInput>, String> {
    const MAX_EMBED_INPUTS: usize = 256;
    const INVALID: &str = "input must be a non-empty string, a non-empty list of tokens, or a non-empty array of them";
    let items = match input {
        Value::Array(a) if !a.first().is_some_and(Value::is_number) => a,
        v => vec![v],
    };
    if items.is_empty() {
        return Err(INVALID.into());
    }
    if items.len() > MAX_EMBED_INPUTS {
        return Err(format!("at most {MAX_EMBED_INPUTS} inputs per embeddings request"));
    }
    let token = |v: &Value| v.as_u64().and_then(|t| u32::try_from(t).ok());
    let one = |v| match v {
        Value::String(s) if !s.is_empty() => Some(EmbedInput::Text(s)),
        Value::Array(a) if !a.is_empty() => a.iter().map(token).collect::<Option<_>>().map(EmbedInput::Tokens),
        _ => None,
    };
    items.into_iter().map(|v| one(v).ok_or_else(|| INVALID.to_string())).collect()
}

fn embedding_base64(v: &[f32]) -> Value {
    use base64::Engine as _;
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    json!(base64::engine::general_purpose::STANDARD.encode(bytes))
}

pub(crate) async fn embeddings(State(st): State<Arc<AppState>>, Body(req): Body<EmbReq>) -> Response {
    st.requests_total.fetch_add(1, Ordering::Relaxed);
    let Some(entry) = st.find_model(&req.model) else {
        return oai_error(StatusCode::NOT_FOUND, "model not found");
    };
    if let Some(e) = not_an_embedding_model(&entry) {
        return oai_error(StatusCode::BAD_REQUEST, e);
    }
    let encoder = entry.is_encoder();
    if !encoder && st.engine_kind(&entry) != "native-vulkan" {
        return oai_error(
            StatusCode::NOT_IMPLEMENTED,
            "this endpoint needs the native engine; the model is served by a llama-server bridge",
        );
    }
    let inputs = match embedding_inputs(req.input) {
        Ok(inputs) => inputs,
        Err(e) => return oai_error(StatusCode::BAD_REQUEST, e),
    };
    let base64 = match req.encoding_format.as_deref() {
        None | Some("float") => false,
        Some("base64") => true,
        Some(_) => return oai_error(StatusCode::BAD_REQUEST, "encoding_format must be \"float\" or \"base64\""),
    };
    let largest = inputs.iter().filter_map(|i| match i {
        EmbedInput::Tokens(t) => t.iter().max(),
        EmbedInput::Text(_) => None,
    });
    if let Some(&t) = largest.max() {
        let rows = ocak_gguf::GgufFile::open(&entry.path)
            .ok()
            .and_then(|g| g.tensor("token_embd.weight").map(|e| e.ne[1]));
        if rows.is_some_and(|n| u64::from(t) >= n) {
            return oai_error(
                StatusCode::BAD_REQUEST,
                format!("input has token {t}, which the model does not know"),
            );
        }
    }
    let dimensions = req.dimensions;
    if let Some(d) = dimensions {
        let width = ocak_gguf::GgufFile::open(&entry.path)
            .ok()
            .and_then(|g| g.arch_u64("embedding_length"));
        if d == 0 || width.is_some_and(|w| d as u64 > w) {
            let max = width.map_or(String::new(), |w| format!(" and at most {w}"));
            return oai_error(StatusCode::BAD_REQUEST, format!("dimensions must be at least 1{max}"));
        }
    }
    if !encoder {
        if let Err(e) = st.ensure_native(&entry).await {
            return oai_error(StatusCode::INTERNAL_SERVER_ERROR, e);
        }
    }
    let (st_c, model) = (Arc::clone(&st), entry.clone());
    let res = tokio::task::spawn_blocking(move || {
        let vectors = if encoder {
            st_c.with_encoder(&model, |enc| enc.embed(&inputs).map_err(|e| e.to_string()))
        } else {
            st_c.with_native_blocking(&model.id, |eng| inputs.iter().map(|t| eng.embed(t)).collect::<Result<Vec<_>, _>>())
        }?;
        let n_tokens: usize = vectors.iter().map(|v| v.1).sum();
        let row = |(idx, (mut vec, _)): (usize, (Vec<f32>, usize))| {
            if let Some(d) = dimensions.filter(|&d| d < vec.len()) {
                vec.truncate(d);
                ocak_engine::normalize(&mut vec);
            }
            let vec = if base64 { embedding_base64(&vec) } else { json!(vec) };
            json!({ "object": "embedding", "index": idx, "embedding": vec })
        };
        Ok::<_, String>((vectors.into_iter().enumerate().map(row).collect::<Vec<_>>(), n_tokens))
    })
    .await;
    match res {
        Ok(Ok((data, n_tokens))) => Json(json!({
            "object": "list",
            "model": entry.id,
            "data": data,
            "usage": { "prompt_tokens": n_tokens, "total_tokens": n_tokens }
        }))
        .into_response(),
        Ok(Err(e)) => oai_error(StatusCode::INTERNAL_SERVER_ERROR, e),
        Err(e) => oai_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

/// OpenAI `logprobs.content` entries for a run of generated tokens.
fn logprob_entries(lps: &[ocak_engine::TokenLogprob]) -> Vec<Value> {
    let tok = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
    lps.iter()
        .map(|t| {
            json!({
                "token": tok(&t.bytes),
                "logprob": t.logprob,
                "bytes": t.bytes,
                "top_logprobs": t.top.iter().map(|(_, b, lp)| json!({ "token": tok(b), "logprob": lp, "bytes": b })).collect::<Vec<_>>()
            })
        })
        .collect()
}

/// A stream chunk with an empty delta that carries only log-probabilities.
/// A stream chunk with a part of the spoken reply.
fn audio_chunk(id: &str, created: u64, model: &str, audio: Value) -> String {
    json!({
        "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
        "choices": [{ "index": 0, "delta": { "audio": audio }, "finish_reason": null }]
    })
    .to_string()
}

/// The next piece of sound; waits for ever without a voice.
async fn next_sound(spoken: &mut Option<crate::voice::Spoken>) -> Option<Result<String, String>> {
    match spoken {
        Some(s) => s.next().await,
        None => std::future::pending().await,
    }
}

fn logprob_chunk(id: &str, created: u64, model: &str, lps: &[ocak_engine::TokenLogprob]) -> String {
    json!({
        "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
        "choices": [{ "index": 0, "delta": {}, "logprobs": { "content": logprob_entries(lps) }, "finish_reason": null }]
    })
    .to_string()
}

// Per-token stream chunks are serialized from typed structs instead of `json!` Value trees.
#[derive(serde::Serialize)]
struct StreamChunk<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: [ChunkChoice<'a>; 1],
}

#[derive(serde::Serialize)]
struct ChunkChoice<'a> {
    index: u32,
    delta: ChunkDelta<'a>,
    finish_reason: Option<&'static str>,
}

#[derive(serde::Serialize)]
struct ChunkDelta<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<&'a str>,
}

/// One `chat.completion.chunk` carrying a reasoning or content delta.
fn delta_chunk(id: &str, created: u64, model: &str, reasoning: bool, s: &str) -> String {
    let delta = if reasoning {
        ChunkDelta {
            reasoning_content: Some(s),
            content: None,
        }
    } else {
        ChunkDelta {
            reasoning_content: None,
            content: Some(s),
        }
    };
    let c = StreamChunk {
        id,
        object: "chat.completion.chunk",
        created,
        model,
        choices: [ChunkChoice {
            index: 0,
            delta,
            finish_reason: None,
        }],
    };
    serde_json::to_string(&c).unwrap_or_default()
}
