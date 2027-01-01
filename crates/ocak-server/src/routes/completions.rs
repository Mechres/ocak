//! OpenAI's legacy text completions, and llama.cpp's `/infill` for editors.
use crate::body::Body;
use crate::*;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use ocak_engine::{FinishReason, GenRequest, GenResult, SamplerParams, TokenLogprob};
use ocak_gguf::catalog::CatalogEntry;
use ocak_tok::fim::Gap;
use serde::Deserialize;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::ReceiverStream;
use uuid::Uuid;

/// Most replies (prompts times `n`) of one request.
const MAX_REPLIES: usize = 128;

#[derive(Debug, Deserialize)]
pub(crate) struct CompReq {
    pub(crate) model: String,
    /// A string, a list of tokens, or a list of them.
    pub(crate) prompt: Value,
    /// The text after the reply (fill-in-the-middle).
    #[serde(default)]
    suffix: String,
    #[serde(default = "def_limit", deserialize_with = "crate::body::limit")]
    pub(crate) max_tokens: Option<usize>,
    #[serde(default, deserialize_with = "de_stop")]
    pub(crate) stop: Vec<String>,
    #[serde(default)]
    pub(crate) stream: bool,
    stream_options: Option<Value>,
    n: Option<usize>,
    #[serde(default)]
    echo: bool,
    logprobs: Option<usize>,
    #[serde(flatten)]
    sampling: Sampling,
}

fn def_limit() -> Option<usize> {
    Some(def_max_tok())
}

#[derive(Debug, Deserialize)]
struct Sampling {
    temperature: Option<f32>,
    top_p: Option<f32>,
    #[serde(default, deserialize_with = "crate::body::top_k")]
    top_k: Option<usize>,
    min_p: Option<f32>,
    repeat_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    seed: Option<i64>,
    #[serde(default, deserialize_with = "crate::body::logit_bias")]
    logit_bias: Vec<(u32, f32)>,
}

impl Sampling {
    fn params(&self, st: &AppState, model: &str) -> SamplerParams {
        // Plain completions keep their historical greedy default when no temperature is given.
        let temperature = Some(self.temperature.unwrap_or(0.0));
        let p = preset_sampler(st, model, temperature, self.top_p, self.top_k);
        SamplerParams {
            min_p: self.min_p.unwrap_or(p.min_p),
            repeat_penalty: self.repeat_penalty.unwrap_or(p.repeat_penalty),
            presence_penalty: self.presence_penalty.unwrap_or(p.presence_penalty),
            frequency_penalty: self.frequency_penalty.unwrap_or(p.frequency_penalty),
            seed: sampler_seed(self.seed),
            logit_bias: self.logit_bias.as_slice().into(),
            ..p
        }
    }
}

enum Prompt {
    Text(String),
    Tokens(Vec<u32>),
}

fn prompts(v: Value) -> Result<Vec<Prompt>, String> {
    let token = |v: &Value| v.as_u64().and_then(|t| u32::try_from(t).ok());
    let one = |v| match v {
        Value::String(s) => Some(Prompt::Text(s)),
        Value::Array(a) => a.iter().map(token).collect::<Option<_>>().map(Prompt::Tokens),
        _ => None,
    };
    let items = match v {
        Value::Array(a) if a.is_empty() => vec![json!("")],
        Value::Array(a) if !a[0].is_number() => a,
        v => vec![v],
    };
    let all = items.into_iter().map(one).collect::<Option<Vec<_>>>();
    all.ok_or_else(|| "prompt must be a string, a list of tokens, or a list of them".into())
}

/// Something to write a reply for.
struct Job {
    prompt: String,
    /// The prompt has markers of our own.
    marked: bool,
    stop: Vec<String>,
}

/// The text of a list of tokens, without a BOS token that `encode` adds again.
fn tokens_text(tok: &ocak_tok::Tokenizer, mut ids: &[u32]) -> Result<String, String> {
    if let Some(t) = ids.iter().find(|&&t| t as usize >= tok.n_vocab()) {
        return Err(format!("prompt has token {t}, which the model does not know"));
    }
    if tok.add_bos() && !ids.is_empty() && tok.bos() == Some(ids[0]) {
        ids = &ids[1..];
    }
    let mut out = String::new();
    for run in ids.chunk_by(|&a, &b| tok.is_special(a) == tok.is_special(b)) {
        // `encode` puts a space in front of text at the very start only.
        let text = match out.is_empty() {
            true => tok.decode(run),
            false => String::from_utf8_lossy(&tok.decode_raw(run)).into_owned(),
        };
        match tok.is_special(run[0]) {
            true => out.extend(run.iter().filter_map(|&t| tok.token_text(t))),
            false => out.push_str(&ocak_tok::template::literal(&text)),
        }
    }
    Ok(out)
}

fn finish(f: FinishReason) -> &'static str {
    match f {
        FinishReason::Length => "length",
        FinishReason::Stop | FinishReason::Cancelled => "stop",
    }
}

/// The legacy `logprobs` object; `at` is where the first token begins in the text.
fn logprobs_json(lps: &[TokenLogprob], at: &mut usize) -> Value {
    let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    let offsets: Vec<usize> = lps
        .iter()
        .map(|t| std::mem::replace(at, *at + text(&t.bytes).chars().count()))
        .collect();
    let top = |t: &TokenLogprob| -> Value { t.top.iter().map(|(_, b, lp)| (text(b), json!(lp))).collect() };
    json!({
        "tokens": lps.iter().map(|t| text(&t.bytes)).collect::<Vec<_>>(),
        "token_logprobs": lps.iter().map(|t| t.logprob).collect::<Vec<_>>(),
        "top_logprobs": lps.iter().map(top).collect::<Vec<_>>(),
        "text_offset": offsets,
    })
}

/// Tokens read, written and taken from the cache.
fn usage_json(counts: &[(usize, usize, usize)]) -> Value {
    let sum = |f: fn(&(usize, usize, usize)) -> usize| counts.iter().map(f).sum::<usize>();
    let (prompt, completion, cached) = (sum(|c| c.0), sum(|c| c.1), sum(|c| c.2));
    json!({
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": { "cached_tokens": cached }
    })
}

fn counts(gr: &GenResult) -> (usize, usize, usize) {
    let t = &gr.timings;
    (t.prompt_n, t.predicted_n, t.cache_n.min(t.prompt_n))
}

/// Several replies to one prompt have read it once.
fn once(reply: usize, c: (usize, usize, usize)) -> (usize, usize, usize) {
    match reply {
        0 => c,
        _ => (0, c.1, 0),
    }
}

fn request(job: &Job, sampler: SamplerParams, max_tokens: Option<usize>, logprobs: Option<usize>) -> GenRequest {
    GenRequest {
        prompt: job.prompt.as_str().into(),
        parse_special: job.marked,
        max_tokens: max_tokens.unwrap_or(usize::MAX),
        sampler,
        stop: job.stop.clone(),
        json_mode: false,
        json_schema: None,
        forced_call: None,
        logprobs,
        thinking: None,
        images: Vec::new(),
        hiddens: None,
        call_tokens: None,
    }
}

/// The model of a request, checked and ready to write.
fn native_entry(st: &Arc<AppState>, model: &str) -> Result<CatalogEntry, Response> {
    let Some(entry) = st.find_model(model) else {
        return Err(oai_error(StatusCode::NOT_FOUND, "model not found"));
    };
    if let Some(e) = not_a_chat_model(&entry) {
        return Err(oai_error(StatusCode::BAD_REQUEST, e));
    }
    if st.engine_kind(&entry) != "native-vulkan" {
        return Err(oai_error(
            StatusCode::NOT_IMPLEMENTED,
            "this endpoint needs the native engine; the model is served by a llama-server bridge",
        ));
    }
    Ok(entry)
}

fn suffix_first(entry: &CatalogEntry) -> bool {
    entry.arch == "mellum" || entry.id.to_lowercase().contains("mellum")
}

const NO_FIM: &str = "this model has no tokens for filling in the middle: leave out `suffix`, or use a code model";

pub(crate) async fn completions(State(st): State<Arc<AppState>>, Body(req): Body<CompReq>) -> Response {
    st.requests_total.fetch_add(1, Ordering::Relaxed);
    let entry = match native_entry(&st, &req.model) {
        Ok(e) => e,
        Err(r) => return r,
    };
    let bad = |e: String| oai_error(StatusCode::BAD_REQUEST, e);
    let asked = match prompts(req.prompt) {
        Ok(p) => p,
        Err(e) => return bad(e),
    };
    let n = req.n.unwrap_or(1);
    if n == 0 || asked.len().saturating_mul(n) > MAX_REPLIES {
        return bad(format!("between 1 and {MAX_REPLIES} replies (prompts times n) per request"));
    }
    if req.logprobs.is_some_and(|k| k > 20) {
        return bad("logprobs must be at most 20".into());
    }
    if req.echo && req.logprobs.is_some() {
        return bad("echo cannot be combined with logprobs: there are none for the tokens of the prompt".into());
    }
    if let Err(e) = crate::tools::check_stop_sequences(&req.stop) {
        return bad(e);
    }
    let needs_tokenizer = !req.suffix.is_empty() || asked.iter().any(|p| matches!(p, Prompt::Tokens(_)));
    let tok = match needs_tokenizer {
        true => cached_tokenizer(entry.path.clone()).await,
        false => None,
    };
    if needs_tokenizer && tok.is_none() {
        return oai_error(StatusCode::INTERNAL_SERVER_ERROR, "could not read the model's tokenizer");
    }
    let jobs = asked.into_iter().map(|p| -> Result<(Job, String), String> {
        let (text, marked) = match (p, &tok) {
            (Prompt::Text(t), _) => (t, false),
            (Prompt::Tokens(ids), Some(tok)) => (tokens_text(tok, &ids)?, true),
            (Prompt::Tokens(_), None) => return Err("no tokenizer".into()),
        };
        // What a reply begins with: the prompt without the markers for a suffix.
        let echo = match req.echo {
            true => plain(&text),
            false => String::new(),
        };
        let mut stop = req.stop.clone();
        let Some(tok) = tok.as_ref().filter(|_| !req.suffix.is_empty()) else {
            let job = Job {
                prompt: text,
                marked,
                stop,
            };
            return Ok((job, echo));
        };
        let gap = Gap {
            prefix: &text,
            suffix: &req.suffix,
            files: &[],
            suffix_first: suffix_first(&entry),
        };
        let (prompt, ends) = ocak_tok::fim::prompt(tok, &gap).ok_or(NO_FIM)?;
        stop.extend(ends);
        let job = Job {
            prompt,
            marked: true,
            stop,
        };
        Ok((job, echo))
    });
    let jobs = match jobs.collect::<Result<Vec<_>, _>>() {
        Ok(j) => j,
        Err(e) => return bad(e),
    };
    if let Err(e) = st.ensure_native(&entry).await {
        return oai_error(StatusCode::INTERNAL_SERVER_ERROR, e);
    }
    let sampler = req.sampling.params(&st, &entry.id);
    let id = format!("cmpl-{}", Uuid::new_v4());
    let created = unix_now();
    let include_usage = req.stream_options.as_ref().is_some_and(|o| o["include_usage"] == true);
    let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(1024);
    let mut replies = Vec::with_capacity(jobs.len() * n);
    for (i, (job, echo)) in jobs.iter().enumerate() {
        for k in 0..n {
            let mut s = sampler.clone();
            if s.seed != 0 {
                s.seed = s.seed.wrapping_add(k as u64).max(1);
            }
            let (done_tx, done_rx) = oneshot::channel();
            let (tok_tx, tok_rx) = mpsc::channel::<String>(batch::TOKEN_CHANNEL_CAP);
            let (lp_tx, lp_rx) = mpsc::unbounded_channel();
            st.batcher.submit(
                Arc::clone(&st),
                batch::BatchJob {
                    model_id: entry.id.clone(),
                    greq: request(job, s, req.max_tokens, req.logprobs),
                    token_tx: req.stream.then_some(tok_tx),
                    lp_tx: (req.stream && req.logprobs.is_some()).then_some(lp_tx),
                    done_tx,
                },
            );
            let index = i * n + k;
            replies.push((index, echo.clone(), tok_rx, lp_rx, done_rx));
        }
    }
    if req.stream {
        let model = entry.id.clone();
        tokio::spawn(async move {
            let chunk =
                |choices: Value| json!({ "id": id, "object": "text_completion", "created": created, "model": model, "choices": choices });
            let parts = replies.into_iter().map(|(index, echo, tok_rx, lp_rx, done_rx)| {
                let choice = move |text: &str, lps: Value, fr: Option<&str>| {
                    chunk(json!([{ "index": index, "text": text, "logprobs": lps, "finish_reason": fr }]))
                };
                stream_one(tx.clone(), choice, echo, tok_rx, lp_rx, done_rx)
            });
            // Dropping the receivers cancels the jobs.
            let all = tokio::select! {
                all = futures::future::join_all(parts) => all,
                _ = tx.closed() => return,
            };
            if include_usage {
                let counts = all.into_iter().enumerate().filter_map(|(i, c)| c.map(|c| once(i % n, c)));
                let counts: Vec<_> = counts.collect();
                let mut last = chunk(json!([]));
                last["usage"] = usage_json(&counts);
                let _ = tx.send(Ok(Event::default().data(last.to_string()))).await;
            }
            let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
        });
        return Sse::new(ReceiverStream::new(rx)).keep_alive(KeepAlive::default()).into_response();
    }
    let (mut choices, mut used, mut timings) = (Vec::new(), Vec::new(), Value::Null);
    for (index, echo, _, _, done_rx) in replies {
        let gr = match done_rx.await {
            Ok(Ok(gr)) => gr,
            Ok(Err(e)) => return oai_error(StatusCode::INTERNAL_SERVER_ERROR, e),
            Err(e) => return oai_error(StatusCode::INTERNAL_SERVER_ERROR, e),
        };
        let lps = req.logprobs.map(|_| logprobs_json(&gr.logprobs, &mut 0));
        let text = echo + &gr.text;
        choices.push(json!({ "index": index, "text": text, "logprobs": lps, "finish_reason": finish(gr.finish_reason) }));
        used.push(once(index % n, counts(&gr)));
        if index == 0 {
            timings = json!(gr.timings);
        }
    }
    Json(json!({
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": entry.id,
        "choices": choices,
        "usage": usage_json(&used),
        "timings": timings
    }))
    .into_response()
}

/// Sends the pieces of one reply; returns what it used.
async fn stream_one(
    tx: mpsc::Sender<Result<Event, Infallible>>,
    choice: impl Fn(&str, Value, Option<&str>) -> Value,
    echo: String,
    mut tok_rx: mpsc::Receiver<String>,
    mut lp_rx: mpsc::UnboundedReceiver<TokenLogprob>,
    done_rx: oneshot::Receiver<Result<GenResult, String>>,
) -> Option<(usize, usize, usize)> {
    let send = |v: Value| {
        let tx = tx.clone();
        async move { tx.send(Ok(Event::default().data(v.to_string()))).await.ok() }
    };
    let mut at = 0;
    let mut lps = || {
        let new: Vec<_> = std::iter::from_fn(|| lp_rx.try_recv().ok()).collect();
        (!new.is_empty()).then(|| logprobs_json(&new, &mut at))
    };
    if !echo.is_empty() {
        send(choice(&echo, Value::Null, None)).await?;
    }
    while let Some(piece) = tok_rx.recv().await {
        if !piece.is_empty() {
            let lp = lps().unwrap_or_default();
            send(choice(&piece, lp, None)).await?;
        }
    }
    let message = match done_rx.await {
        Ok(Ok(gr)) if gr.finish_reason != FinishReason::Cancelled => {
            let lp = lps().unwrap_or_default();
            send(choice("", lp, Some(finish(gr.finish_reason)))).await?;
            return Some(counts(&gr));
        }
        Ok(Ok(_)) => "generation was cancelled before it finished".to_string(),
        Ok(Err(e)) => e,
        Err(_) => "generation failed or model swapped".to_string(),
    };
    send(json!({ "error": { "message": message, "type": "server_error", "code": null } })).await?;
    None
}

/// Text without the marks of `ocak_tok::template::literal`.
fn plain(s: &str) -> String {
    use ocak_tok::tokenizer::{LITERAL_CLOSE, LITERAL_OPEN};
    s.replace([LITERAL_OPEN, LITERAL_CLOSE], "")
}

#[derive(Debug, Deserialize)]
pub(crate) struct TokenizeReq {
    /// The loaded model when missing, as in llama.cpp, which has only one.
    model: Option<String>,
    #[serde(default)]
    content: String,
    /// Adds the BOS token, if the model has one.
    #[serde(default)]
    add_special: bool,
    #[serde(default)]
    parse_special: Option<bool>,
    #[serde(default)]
    with_pieces: bool,
}

#[derive(Debug, Deserialize)]
pub(crate) struct DetokenizeReq {
    model: Option<String>,
    tokens: Vec<u32>,
}

fn named_or_loaded(st: &AppState, model: Option<&String>) -> Result<CatalogEntry, Response> {
    let loaded = || st.active_meta.read().unwrap().as_ref().map(|m| m.0.clone());
    let Some(model) = model.filter(|m| !m.is_empty()).cloned().or_else(loaded) else {
        return Err(oai_error(StatusCode::BAD_REQUEST, "no model is loaded: name one in `model`"));
    };
    st.find_model(&model)
        .ok_or_else(|| oai_error(StatusCode::NOT_FOUND, "model not found"))
}

async fn tokenizer_of(st: &AppState, model: Option<&String>) -> Result<Arc<ocak_tok::Tokenizer>, Response> {
    let entry = named_or_loaded(st, model)?;
    let tok = cached_tokenizer(entry.path.clone()).await;
    tok.ok_or_else(|| oai_error(StatusCode::BAD_REQUEST, "this model has no tokenizer that Ocak can read"))
}

/// What a token stands for, special tokens by name.
fn piece(tok: &ocak_tok::Tokenizer, id: u32) -> Vec<u8> {
    match tok.is_special(id) {
        true => tok.token_text(id).unwrap_or_default().as_bytes().to_vec(),
        false => tok.token_bytes(id),
    }
}

/// llama.cpp's `/tokenize`.
pub(crate) async fn tokenize(State(st): State<Arc<AppState>>, Body(req): Body<TokenizeReq>) -> Response {
    let tok = match tokenizer_of(&st, req.model.as_ref()).await {
        Ok(t) => t,
        Err(r) => return r,
    };
    let done = tokio::task::spawn_blocking(move || {
        let ids = tok.encode(&req.content, req.add_special, req.parse_special.unwrap_or(true));
        if !req.with_pieces {
            return json!({ "tokens": ids });
        }
        let piece = |&id: &u32| {
            // A part of a character as its bytes.
            let piece = String::from_utf8(piece(&tok, id)).map_or_else(|e| json!(e.into_bytes()), |s| json!(s));
            json!({ "id": id, "piece": piece })
        };
        json!({ "tokens": ids.iter().map(piece).collect::<Vec<_>>() })
    });
    match done.await {
        Ok(v) => Json(v).into_response(),
        Err(e) => oai_error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

/// llama.cpp's `/detokenize`.
pub(crate) async fn detokenize(State(st): State<Arc<AppState>>, Body(req): Body<DetokenizeReq>) -> Response {
    let tok = match tokenizer_of(&st, req.model.as_ref()).await {
        Ok(t) => t,
        Err(r) => return r,
    };
    if let Some(t) = req.tokens.iter().find(|&&t| t as usize >= tok.n_vocab()) {
        return oai_error(
            StatusCode::BAD_REQUEST,
            format!("there is token {t}, which the model does not know"),
        );
    }
    let bytes: Vec<u8> = req.tokens.iter().flat_map(|&t| piece(&tok, t)).collect();
    Json(json!({ "content": String::from_utf8_lossy(&bytes) })).into_response()
}

#[derive(Debug, Deserialize)]
struct ExtraFile {
    #[serde(default)]
    filename: String,
    #[serde(default)]
    text: String,
}

#[derive(Debug, Deserialize)]
pub(crate) struct InfillReq {
    /// The loaded model when missing.
    model: Option<String>,
    #[serde(default)]
    input_prefix: String,
    #[serde(default)]
    input_suffix: String,
    #[serde(default)]
    input_extra: Vec<ExtraFile>,
    /// What the line to fill in has already.
    #[serde(default)]
    prompt: String,
    #[serde(default, deserialize_with = "crate::body::limit", alias = "max_tokens")]
    n_predict: Option<usize>,
    #[serde(default, deserialize_with = "de_stop")]
    stop: Vec<String>,
    #[serde(default)]
    stream: bool,
    #[serde(flatten)]
    sampling: Sampling,
}

/// llama.cpp's `/infill`, as its editor plugins use it.
pub(crate) async fn infill(State(st): State<Arc<AppState>>, Body(req): Body<InfillReq>) -> Response {
    st.requests_total.fetch_add(1, Ordering::Relaxed);
    let entry = match named_or_loaded(&st, req.model.as_ref()).and_then(|e| native_entry(&st, &e.id)) {
        Ok(e) => e,
        Err(r) => return r,
    };
    if req.stream {
        return oai_error(
            StatusCode::BAD_REQUEST,
            "/infill does not stream: use /v1/completions with `suffix`",
        );
    }
    if let Err(e) = crate::tools::check_stop_sequences(&req.stop) {
        return oai_error(StatusCode::BAD_REQUEST, e);
    }
    let Some(tok) = cached_tokenizer(entry.path.clone()).await else {
        return oai_error(StatusCode::INTERNAL_SERVER_ERROR, "could not read the model's tokenizer");
    };
    let files: Vec<_> = req.input_extra.into_iter().map(|f| (f.filename, f.text)).collect();
    let gap = Gap {
        prefix: &req.input_prefix,
        suffix: &req.input_suffix,
        files: &files,
        suffix_first: suffix_first(&entry),
    };
    let Some((mut prompt, ends)) = ocak_tok::fim::prompt(&tok, &gap) else {
        return oai_error(StatusCode::BAD_REQUEST, NO_FIM);
    };
    prompt.push_str(&ocak_tok::template::literal(&req.prompt));
    let job = Job {
        prompt,
        marked: true,
        stop: req.stop.into_iter().chain(ends).collect(),
    };
    if let Err(e) = st.ensure_native(&entry).await {
        return oai_error(StatusCode::INTERNAL_SERVER_ERROR, e);
    }
    let greq = request(&job, req.sampling.params(&st, &entry.id), req.n_predict, None);
    let (done_tx, done_rx) = oneshot::channel();
    st.batcher.submit(
        Arc::clone(&st),
        batch::BatchJob {
            model_id: entry.id.clone(),
            greq,
            token_tx: None,
            lp_tx: None,
            done_tx,
        },
    );
    match done_rx.await {
        Ok(Ok(gr)) => Json(json!({
            "index": 0,
            "content": gr.text,
            "model": entry.id,
            "stop": true,
            "stop_type": if gr.finish_reason == FinishReason::Length { "limit" } else { "eos" },
            "tokens_predicted": gr.timings.predicted_n,
            "tokens_evaluated": gr.timings.prompt_n,
            "tokens_cached": gr.timings.cache_n,
            "truncated": false,
            "timings": gr.timings
        }))
        .into_response(),
        Ok(Err(e)) => oai_error(StatusCode::INTERNAL_SERVER_ERROR, e),
        Err(e) => oai_error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}
