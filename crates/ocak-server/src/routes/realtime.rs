//! `/v1/realtime`: live conversation over a WebSocket, with the messages of OpenBMB's server for MiniCPM-o (their demo page
//! and apps speak them). The client sends the microphone's sound as it comes, `input.append`; for every second the model
//! hears (and sees, with pictures of a camera in the message) it listens (`response.output.delta`, kind `listen`) or speaks
//! (kinds `text` and `audio`), also while the user talks. With tools it can make calls at the same time, and is told their
//! results. Clients of OpenAI's Realtime API are understood as well.
mod openai;
mod tell;

use self::tell::{Call, Dialect, Out, Teller, Unit, VOICE_RATE};
use crate::batch::Conversation;
use crate::state::LiveModel;
use crate::tools::{parse_tool_calls, ToolDef, ToolDialect};
use crate::voice::Voice;
use crate::AppState;
use axum::extract::ws::{CloseFrame, Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Query, State};
use axum::http::HeaderMap;
use axum::response::Response;
use base64::Engine as _;
use futures::{SinkExt, StreamExt};
use ocak_engine::audio::input::ChatAudioEncoder;
use ocak_engine::audio::minicpmo::tts::Sampling;
use ocak_engine::engine::live::{Live, LiveEvent, LiveStep, Silent, SilentPart, MOST_SILENT, MOST_SILENT_SPEAKING, ROWS_PER_SECOND};
use ocak_engine::vision::VisionEncoder;
use ocak_engine::EngineError;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot};

/// Samples per second that the model hears.
const RATE: usize = 16_000;
/// How far back the encoder listens for each second. The model itself remembers everything.
const HEARD: usize = 8 * RATE;
/// Sound that may wait for the model. More means that it cannot keep up.
const MOST_WAITING: usize = 60 * RATE;
/// With this much sound waiting, pictures are left out until the model has caught up.
const LATE: usize = 2 * RATE;
/// Pictures of a second that the model gets to see.
const MOST_PICTURES: usize = 4;
const MOST_MESSAGE: usize = 16 << 20;
/// A client has to say what it wants within this time.
const START_WAIT: Duration = Duration::from_secs(30);
/// A connection from which nothing comes for this long is given up.
const QUIET_WAIT: Duration = Duration::from_secs(300);
/// The model's own first sentence, and what it otherwise gets wrong: it denied that it can see the user with the camera on, and
/// made up what it sees with the camera off. `ui.html` has the same text for a system prompt of the user.
const SYSTEM_PROMPT: &str = "Streaming Omni Conversation.\nYou are talking with the user live. You hear them, and when their \
camera is on, you see them: a picture comes every second. When no picture comes, the camera is off and you see nothing.";
/// The model's own prompt for conversations with tools (openbmb/MiniCPM-o-5_5, Apache 2.0), without its last sentence, which
/// is about a recording of a voice.
const AGENT_PROMPT: &str = "You are operating in duplex Agent mode. The timeline is organized into units of approximately one \
second. In the user_video_slot, you receive one frame of the user's video for the current unit. In the user_audio_slot, you \
receive the user's speech for the current unit. When you need to speak, make a speak decision in the ai_spoken_slot and \
generate the text to be spoken during the current unit; otherwise, make a listen decision. In the ai_non_spoken_slot, you may \
generate tool_call content, but you must not generate think content; if no additional action is needed, generate no_action. In \
the input_event_slot, you receive tool results or other independent event information. Unless there are other special \
requirements, you must follow these interaction principles: you should not speak while the user is speaking. You should begin \
replying to the user in the unit where the user finishes expressing their intent. If the user's intent can be answered without \
any tool call, you should only generate the text to be spoken in the ai_spoken_slot. If the user's request requires a tool call \
to fulfill, then in that same unit you should begin generating a short filler sentence in the ai_spoken_slot to acknowledge the \
task, and at the same time begin generating the tool call content in the ai_non_spoken_slot of that unit.";
/// Tokens of the silent part of a second between two looks at the clock; other replies get their turn there.
const SILENT_AT_ONCE: usize = 8;
/// From this time on into a second, the silent part of it ends when the next one is waiting.
const SILENT_UNTIL: Duration = Duration::from_millis(900);
/// Bytes of an event that are kept, far more than the model reads of it.
const MOST_EVENT: usize = 128 << 10;
/// Events that may wait for the model.
const MOST_EVENTS: usize = 256;
/// How long a client that may be OpenAI's or OpenBMB's has for its first message.
const WHO_WAIT: Duration = Duration::from_millis(500);
/// A client of OpenAI's that sends no sound for this long gets seconds of silence, or the model could not answer it.
const CLOCK_AFTER: Duration = Duration::from_millis(1500);
/// So many at most after the last thing that happened.
const MOST_SILENCE: usize = 20;

#[derive(Deserialize)]
pub(crate) struct Params {
    model: Option<String>,
    mode: Option<String>,
}

pub(crate) async fn realtime(
    State(st): State<Arc<AppState>>,
    Query(q): Query<Params>,
    headers: HeaderMap,
    ws: WebSocketUpgrade,
) -> Response {
    let who = who(&headers, &q);
    ws.protocols(["map.realtime", "realtime"])
        .max_message_size(MOST_MESSAGE)
        .on_upgrade(move |socket| serve(st, q, who, socket))
}

/// The dialect that a client speaks, if that can be seen before its first message.
fn who(headers: &HeaderMap, q: &Params) -> Option<Dialect> {
    let of = |name: &str| headers.get(name).and_then(|v| v.to_str().ok()).unwrap_or("");
    let protocols: Vec<&str> = of("sec-websocket-protocol").split(',').map(str::trim).collect();
    let beta = of("openai-beta").contains("realtime=v1") || protocols.contains(&"openai-beta.realtime-v1");
    if protocols.contains(&"map.realtime") || q.mode.is_some() {
        Some(Dialect::Plain)
    } else if beta || protocols.contains(&"realtime") {
        Some(Dialect::OpenAi { beta })
    } else {
        None
    }
}

/// Why a conversation ended early: a code for programs, a sentence for people.
struct Refusal(&'static str, String);

impl Refusal {
    fn failed(e: impl ToString) -> Self {
        Self("server_error", e.to_string())
    }
    fn wrong(e: impl ToString) -> Self {
        Self("invalid_request", e.to_string())
    }
}

async fn serve(st: Arc<AppState>, q: Params, who: Option<Dialect>, socket: WebSocket) {
    let (mut sink, stream) = socket.split();
    let (out, mut events) = mpsc::unbounded_channel::<Value>();
    let writer = tokio::spawn(async move {
        while let Some(e) = events.recv().await {
            let end = e["type"] == "session.closed";
            if end && e["reason"].is_null() {
                break; // for a client that does not know this message
            }
            if sink.send(Message::Text(e.to_string().into())).await.is_err() {
                break;
            }
            if end {
                break;
            }
        }
        let bye = CloseFrame {
            code: 1000,
            reason: "".into(),
        };
        let _ = sink.send(Message::Close(Some(bye))).await;
        // When the client closed first, this is what sends the answer to that.
        let _ = sink.flush().await;
    });
    let id = format!("sess_{}", uuid::Uuid::new_v4().simple());
    let mut dialect = who;
    let reason = match converse(&st, &q, &mut dialect, stream, &out, &id).await {
        Ok(reason) => reason,
        Err(Refusal(code, message)) => {
            tracing::warn!(code, message, "live conversation ended");
            let kind = match (code, dialect) {
                ("server_error", _) => "server_error",
                (_, Some(Dialect::OpenAi { .. })) => "invalid_request_error",
                _ => "client_error",
            };
            let _ = out.send(json!({"type": "error", "error": {"code": code, "message": message, "type": kind}}));
            code
        }
    };
    let _ = out.send(match dialect {
        Some(Dialect::OpenAi { .. }) => json!({"type": "session.closed"}),
        _ => json!({"type": "session.closed", "session_id": id, "reason": reason}),
    });
    drop(out);
    // A client that does not read must not keep this task.
    let _ = tokio::time::timeout(Duration::from_secs(10), writer).await;
}

/// The next message as JSON. None: the client is gone.
async fn next(stream: &mut (impl StreamExt<Item = Result<Message, axum::Error>> + Unpin)) -> Result<Option<Value>, Refusal> {
    loop {
        match stream.next().await {
            Some(Ok(Message::Text(t))) => {
                let v: Value = serde_json::from_str(&t).map_err(|e| Refusal("invalid_json", e.to_string()))?;
                return match v["type"].is_string() {
                    true => Ok(Some(v)),
                    false => Err(Refusal("invalid_event", "a message is an object with a `type`".into())),
                };
            }
            Some(Ok(Message::Binary(_))) => return Err(Refusal("invalid_event", "messages are JSON text".into())),
            Some(Ok(Message::Ping(_) | Message::Pong(_))) => {}
            Some(Ok(Message::Close(_)) | Err(_)) | None => return Ok(None),
        }
    }
}

/// What the client asks for before the conversation.
#[derive(Clone, Debug)]
struct Wish {
    system: String,
    speak: bool,
    fast: bool,
    /// The model has a silent part in every second, for calls.
    agent: bool,
    tools: Vec<ToolDef>,
}

impl Wish {
    fn agent() -> Self {
        Self {
            system: AGENT_PROMPT.into(),
            speak: true,
            fast: crate::voice::fast(None),
            agent: true,
            tools: Vec::new(),
        }
    }

    /// The system prompt with the tools, as in the reference.
    fn prompt(&self) -> String {
        if self.tools.is_empty() {
            return self.system.clone();
        }
        let tool = |t: &ToolDef| {
            let mut f = json!({"name": t.name});
            if !t.description.is_empty() {
                f["description"] = json!(t.description);
            }
            f["parameters"] = t.parameters.clone();
            if t.strict {
                f["strict"] = json!(true);
            }
            json!({"type": "function", "function": f})
        };
        let tools = ocak_tok::template::python_json(&self.tools.iter().map(tool).collect());
        format!(
            "{}\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{tools}\n</tools>\n\
            \nTool usage guidelines:\n\
            - You may call zero or more functions. If no function calls are needed, just answer normally and do not include any \
            <function ... </function>.\n\
            - When calling a function, return an XML object within <function ... </function> using:\n\
            <function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n\
            - param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: \
            <param name=\"param-name\"><![CDATA[...multi-line value...]]></param>",
            self.system.trim_end()
        )
    }
}

fn wish(payload: &Value) -> Result<Wish, String> {
    if !(payload.is_object() || payload.is_null()) {
        return Err("`payload` is not an object".into());
    }
    let list = payload["tools"].as_array().map_or(&[][..], Vec::as_slice);
    let tools = crate::tools::extract_openai_tools(list);
    if tools.len() != list.len() {
        return Err("`tools` has something that is not a function with a name".into());
    }
    let agent = payload["fc_duplex"] == true || (!tools.is_empty() && payload["fc_duplex"] != false);
    let segments = payload["system"]["segments"].as_array();
    let from_segments = segments.map(|s| s.iter().filter_map(|p| p["text"].as_str()).collect::<Vec<_>>().join("\n"));
    let system = [&payload["system_prompt"], &payload["instructions"], &payload["system"]]
        .iter()
        .find_map(|v| v.as_str().map(str::to_string))
        .or(from_segments)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| if agent { AGENT_PROMPT } else { SYSTEM_PROMPT }.into());
    // Without its protocol explained, the model talks to users that are not there and repeats its calls.
    let system = match agent && !system.contains("_slot") {
        true => format!("{AGENT_PROMPT}\n\n{system}"),
        false => system,
    };
    Ok(Wish {
        system,
        speak: payload["generate_audio"] != false,
        fast: crate::voice::fast(Some(payload)),
        agent,
        tools: if agent { tools } else { Vec::new() },
    })
}

/// The result of a tool as text.
fn content(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        v => ocak_tok::template::python_json(v),
    }
}

/// The pictures in an `input.append`: PNG or JPEG files as base64 or `data:` URLs.
fn pictures(input: &Value) -> Result<Vec<Vec<u8>>, String> {
    let list = match &input["video_frames"] {
        Value::Null => return Ok(Vec::new()),
        v => v.as_array().ok_or("`input.video_frames` is not a list")?,
    };
    if list.len() > MOST_PICTURES {
        return Err(format!("`input.video_frames` has {} pictures; {MOST_PICTURES} at most", list.len()));
    }
    let one = |v: &Value| {
        let s = v.as_str().ok_or("`input.video_frames` holds something that is no text")?;
        match s.starts_with("data:") {
            true => crate::vision::data_url_bytes(s),
            false => crate::vision::base64_bytes(s),
        }
    };
    let list: Result<_, String> = list.iter().map(one).collect();
    list.map_err(|e| format!("`input.video_frames`: {e}"))
}

/// The sound in an `input.append`: a WAV file, or 32-bit float samples at 16 kHz.
fn sound(input: &Value) -> Result<Vec<f32>, String> {
    let b64 = input["audio"].as_str().or(input["audio_base64"].as_str());
    let b64 = b64.ok_or("`input.audio` is missing: base64 of 16 kHz mono sound, 32-bit float samples or a WAV file")?;
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .map_err(|e| format!("`input.audio`: {e}"))?;
    if bytes.starts_with(b"RIFF") {
        return crate::vision::decode_audio(&bytes);
    }
    if bytes.is_empty() || bytes.len() % 4 != 0 {
        return Err("`input.audio` holds no 32-bit float samples".into());
    }
    let x: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    match x.iter().all(|v| v.is_finite()) {
        true => Ok(x.iter().map(|v| v.clamp(-1.0, 1.0)).collect()),
        false => Err("`input.audio` has samples that are not numbers".into()),
    }
}

/// What a message of the client means.
enum Order {
    /// Sound of the user, in a protocol where it comes alone.
    Sound(Vec<f32>),
    Picture(Vec<u8>),
    /// A piece of the user's sound, and what the camera saw.
    Heard {
        samples: Vec<f32>,
        pictures: Vec<Vec<u8>>,
        id: Value,
        /// The model has to listen.
        hold: bool,
    },
    Event(LiveEvent),
    /// The rest of what the model is saying is not wanted.
    Hush,
}

/// `e` without an end that nobody will read.
fn shorter(mut e: LiveEvent) -> LiveEvent {
    let (LiveEvent::Result { content, .. } | LiveEvent::News(content)) = &mut e;
    if content.len() > MOST_EVENT {
        let cut = (0..=MOST_EVENT).rev().find(|i| content.is_char_boundary(*i)).unwrap_or(0);
        *content = content[..cut].into();
    }
    e
}

/// Reads the client's messages during a conversation.
struct Reader {
    openai: Option<openai::Reader>,
    agent: bool,
    sees: bool,
    /// Results that come in pieces.
    parts: Vec<(String, String)>,
}

impl Reader {
    /// None: the client wants to stop.
    fn read(&mut self, m: &Value, tell: &Teller) -> Result<Option<Vec<Order>>, Refusal> {
        if let Some(r) = &mut self.openai {
            if m["type"] == "session.update" {
                let e = "a conversation keeps the session it began with: send `session.update` before the first sound";
                complain(tell, m, e);
                return Ok(Some(Vec::new()));
            }
            return Ok(Some(match r.read(m) {
                Ok((orders, told)) => {
                    told.into_iter().for_each(|t| tell.send(t));
                    orders
                }
                Err(e) => {
                    complain(tell, m, &e);
                    Vec::new()
                }
            }));
        }
        let id = || match m["tool_call_id"].as_str() {
            Some(id) if !id.is_empty() => Ok(id.to_string()),
            _ => Err(Refusal::wrong("`tool_call_id` is missing")),
        };
        let kind = m["type"].as_str().unwrap_or("");
        if !self.agent && (kind.starts_with("input.tool_result") || kind == "input.standalone_event") {
            return Err(Refusal::wrong(
                "this conversation has no tools: start it with `\"fc_duplex\": true`",
            ));
        }
        let order = match kind {
            "input.append" => {
                let pictures = pictures(&m["input"]).map_err(Refusal::wrong)?;
                if !(self.sees || pictures.is_empty()) {
                    return Err(Refusal("input_mode_error", "`mode=audio` takes no pictures".into()));
                }
                Order::Heard {
                    samples: sound(&m["input"]).map_err(Refusal::wrong)?,
                    pictures,
                    id: m["input"]["input_id"].clone(),
                    hold: m["input"]["force_listen"] == true,
                }
            }
            "input.tool_result" => Order::Event(LiveEvent::Result {
                call: id()?,
                content: content(&m["content"]),
            }),
            "input.tool_result.delta" => {
                let (id, more) = (
                    id()?,
                    [&m["delta"], &m["content"]].into_iter().find_map(Value::as_str).unwrap_or(""),
                );
                let at = self.parts.iter().position(|(i, _)| *i == id).unwrap_or(self.parts.len());
                if at == self.parts.len() {
                    if at == MOST_EVENTS {
                        return Err(Refusal::wrong("too many unfinished tool results"));
                    }
                    self.parts.push((id, String::new()));
                }
                // More than the model reads is not kept.
                if self.parts[at].1.len() < 1 << 20 {
                    self.parts[at].1.push_str(more);
                }
                return Ok(Some(Vec::new()));
            }
            "input.tool_result.done" => {
                let call = id()?;
                let at = self.parts.iter().position(|(i, _)| *i == call);
                let so_far = at.map(|at| self.parts.swap_remove(at).1);
                let whole = Some(&m["content"]).filter(|c| !c.is_null()).map(content);
                Order::Event(LiveEvent::Result {
                    call,
                    content: whole.or(so_far).unwrap_or_default(),
                })
            }
            "input.standalone_event" => match m["content"].as_str().filter(|c| !c.is_empty()) {
                Some(c) => Order::Event(LiveEvent::News(c.into())),
                None => return Err(Refusal::wrong("`content` has to be a text")),
            },
            "session.close" => return Ok(None),
            other => return Err(Refusal("invalid_event", format!("unknown message `{other}`"))),
        };
        Ok(Some(vec![order]))
    }
}

/// Tells a client of OpenAI's that a message was wrong; the conversation goes on.
fn complain(tell: &Teller, m: &Value, e: &str) {
    tell.send(json!({"type": "error", "error": {"type": "invalid_request_error", "code": "invalid_event", "message": e, "param": null, "event_id": m["event_id"]}}));
}

/// A second for the model.
struct Second<'a> {
    pictures: Vec<Vec<u8>>,
    /// Ends with the second, and starts with what was heard before.
    sound: &'a [f32],
    input: &'a Value,
    hold: bool,
}

async fn converse(
    st: &Arc<AppState>,
    q: &Params,
    who: &mut Option<Dialect>,
    mut stream: impl StreamExt<Item = Result<Message, axum::Error>> + Unpin + Send + 'static,
    out: &Out,
    id: &str,
) -> Result<&'static str, Refusal> {
    let (sees, needs_sight) = match q.mode.as_deref() {
        None | Some("full_duplex") => (true, false),
        Some("omni") => (true, true),
        Some("audio") => (false, false),
        Some(m) => return Err(Refusal("input_mode_error", format!("`mode` is `audio` or `omni`, not `{m}`"))),
    };
    let mut early = None;
    if who.is_none() {
        // OpenAI's clients may wait for `session.created`, the others begin.
        if let Ok(m) = tokio::time::timeout(WHO_WAIT, next(&mut stream)).await {
            let Some(m) = m? else { return Ok("client_closed") };
            let kind = m["type"].as_str().unwrap_or("");
            if matches!(kind, "session.init" | "session.close" | "input.append") {
                *who = Some(Dialect::Plain);
            }
            early = Some(m);
        }
    }
    let openai = match *who.get_or_insert(Dialect::OpenAi { beta: false }) {
        d @ Dialect::OpenAi { .. } => Some(d),
        _ => None,
    };
    // One at a time: two would not keep up on the machines this is for.
    let _seat = Arc::clone(&st.live_seat)
        .try_acquire_owned()
        .map_err(|_| Refusal("server_busy", "another live conversation is going on".into()))?;
    let model;
    let wish = if let Some(d) = openai {
        model = st.live_model(q.model.as_deref()).map_err(Refusal::wrong)?;
        // These clients send sound as soon as there is a session, so the model has to be there first.
        st.ensure_native(&model.entry).await.map_err(Refusal::failed)?;
        st.ensure_audio(&model.entry, &model.audio).await.map_err(Refusal::failed)?;
        let tell = Teller::new(out.clone(), d, true);
        let mut wish = Wish::agent();
        tell.send(json!({"type": "session.created", "session": openai::session(id, &model.entry.id, &wish)}));
        loop {
            let m = match early.take() {
                Some(m) => m,
                None => match tokio::time::timeout(QUIET_WAIT, next(&mut stream)).await {
                    Ok(Ok(Some(m))) => m,
                    Ok(Ok(None)) => return Ok("client_closed"),
                    Ok(Err(e)) => return Err(e),
                    Err(_) => return Err(Refusal("input_timeout", "nothing came for five minutes".into())),
                },
            };
            if m["type"] == "session.init" {
                let e = "for OpenBMB's messages connect with the subprotocol `map.realtime` or `?mode=`, or send `session.init` at once";
                return Err(Refusal::wrong(e));
            }
            if m["type"] != "session.update" {
                early = Some(m);
                break wish;
            }
            match openai::update(&wish, &m["session"]) {
                Ok(w) => {
                    wish = w;
                    tell.send(json!({"type": "session.updated", "session": openai::session(id, &model.entry.id, &wish)}));
                }
                Err(e) => complain(&tell, &m, &e),
            }
        }
    } else {
        let _ = out.send(json!({"type": "session.queue_done"}));
        let first = match early.take() {
            Some(m) => Some(m),
            None => tokio::time::timeout(START_WAIT, next(&mut stream))
                .await
                .map_err(|_| Refusal("init_timeout", "no `session.init` came".into()))??,
        };
        let Some(first) = first else { return Ok("client_closed") };
        let wish = match first["type"].as_str() {
            Some("session.init") => wish(&first["payload"]).map_err(Refusal::wrong)?,
            Some("input.append") => {
                early = Some(first);
                wish(&Value::Null).map_err(Refusal::wrong)?
            }
            Some("session.close") => return Ok("client_closed"),
            _ => return Err(Refusal::wrong("the first message has to be `session.init`")),
        };
        model = st.live_model(q.model.as_deref()).map_err(Refusal::wrong)?;
        if wish.agent {
            *who = Some(Dialect::Tools);
        }
        wish
    };
    let dialect = who.unwrap_or(Dialect::Plain);
    let tell = Arc::new(Teller::new(out.clone(), dialect, wish.speak));
    let waiting = Arc::new(AtomicUsize::new(0));
    let mut talk = Talk::start(st, &model, &wish, &tell, &waiting).await?;
    if needs_sight {
        talk.open_eye().await?;
    }
    if openai.is_none() {
        let mut config = json!({"generate_audio": wish.speak, "sample_rate": VOICE_RATE, "input_sample_rate": RATE, "unit_sec": 1.0});
        if wish.agent {
            config["fc_duplex"] = json!(true);
            config["non_spoken_budget_while_listening"] = json!(MOST_SILENT);
            config["non_spoken_budget_while_speaking"] = json!(MOST_SILENT_SPEAKING);
        }
        let _ = out.send(json!({
            "type": "session.created",
            "session_id": id,
            "mode": "full_duplex",
            "model": {"id": model.entry.id, "profile_id": model.entry.id},
            "session_config": config,
        }));
    }

    let (tx, mut orders) = mpsc::unbounded_channel::<Result<Order, Refusal>>();
    let events_waiting = Arc::new(AtomicUsize::new(0));
    let reader = tokio::spawn({
        let (waiting, events_waiting, tell) = (Arc::clone(&waiting), Arc::clone(&events_waiting), Arc::clone(&tell));
        let mut read = Reader {
            openai: openai.map(|_| openai::Reader::default()),
            agent: wish.agent,
            sees,
            parts: Vec::new(),
        };
        async move {
            loop {
                let m = match early.take() {
                    Some(m) => Ok(Ok(Some(m))),
                    None => tokio::time::timeout(QUIET_WAIT, next(&mut stream)).await,
                };
                let m = match m {
                    Ok(Ok(Some(m))) => m,
                    Ok(Ok(None)) => return,
                    Ok(Err(e)) => return drop(tx.send(Err(e))),
                    Err(_) => return drop(tx.send(Err(Refusal("input_timeout", "no sound came for five minutes".into())))),
                };
                let some = match read.read(&m, &tell) {
                    Ok(Some(some)) => some,
                    Ok(None) => return,
                    Err(e) => return drop(tx.send(Err(e))),
                };
                for o in some {
                    let n = match &o {
                        Order::Sound(x) => x.len(),
                        Order::Heard { samples, .. } => samples.len(),
                        _ => 0,
                    };
                    let is_event = usize::from(matches!(o, Order::Event(_) | Order::Picture(_)));
                    let e = if waiting.fetch_add(n, Ordering::AcqRel) + n > MOST_WAITING {
                        Some("more than a minute of sound is waiting: the model cannot keep up")
                    } else if events_waiting.fetch_add(is_event, Ordering::AcqRel) + is_event > MOST_EVENTS {
                        Some("too many events are waiting: the model cannot keep up")
                    } else {
                        None
                    };
                    let o = e.map_or(Ok(o), |e| Err(Refusal("too_slow", e.into())));
                    let bad = o.is_err();
                    if tx.send(o).is_err() || bad {
                        return;
                    }
                }
            }
        }
    });
    let r = async {
        let mut ear: Vec<f32> = Vec::new();
        let mut seen: Vec<Vec<u8>> = Vec::new(); // the latest pictures, not shown to the model yet
        let mut new = 0; // samples at the end of `ear` that the model has not heard
        let (mut last_sound, mut silences) = (Instant::now(), 0);
        let mut input = Value::Null;
        loop {
            let order = tokio::select! {
                o = orders.recv() => o.map(Some),
                _ = tokio::time::sleep(Duration::from_millis(100)) => Some(None),
            };
            let mut held = false;
            match order {
                None => return Ok("client_closed"),
                Some(None) => {
                    if st.batcher.closing() {
                        return Ok("server_closing");
                    }
                    // Without sound there is no time for the model.
                    let quiet = last_sound.elapsed() >= CLOCK_AFTER + Duration::from_secs(silences as u64);
                    if openai.is_none() || !quiet || (silences >= MOST_SILENCE && !talk.busy()) {
                        continue;
                    }
                    silences += 1;
                    waiting.fetch_add(RATE - new % RATE, Ordering::AcqRel);
                    ear.resize(ear.len() + RATE - new % RATE, 0.0);
                    new += RATE - new % RATE;
                }
                Some(Some(o)) => match o? {
                    Order::Sound(samples) => {
                        (last_sound, silences) = (Instant::now(), 0);
                        new += samples.len();
                        ear.extend(samples);
                    }
                    Order::Heard {
                        samples,
                        pictures,
                        id,
                        hold,
                    } => {
                        if !pictures.is_empty() {
                            seen = pictures;
                        }
                        (input, held) = (id, hold);
                        new += samples.len();
                        ear.extend(samples);
                    }
                    Order::Picture(p) => {
                        events_waiting.fetch_sub(1, Ordering::AcqRel);
                        silences = 0;
                        last_sound = last_sound.max(Instant::now().checked_sub(CLOCK_AFTER).unwrap_or(last_sound));
                        seen.push(p);
                        let extra = seen.len().saturating_sub(MOST_PICTURES);
                        seen.drain(..extra);
                    }
                    Order::Event(e) => {
                        events_waiting.fetch_sub(1, Ordering::AcqRel);
                        silences = 0;
                        last_sound = last_sound.max(Instant::now().checked_sub(CLOCK_AFTER).unwrap_or(last_sound));
                        if talk.events.len() == MOST_EVENTS {
                            return Err(Refusal("too_slow", "too many events are waiting: the model cannot keep up".into()));
                        }
                        talk.events.push_back(shorter(e));
                    }
                    Order::Hush => tell.hush(),
                },
            }
            while new >= RATE {
                if st.batcher.closing() {
                    return Ok("server_closing");
                }
                let end = ear.len() - new + RATE;
                let mut pictures = std::mem::take(&mut seen);
                if waiting.load(Ordering::Acquire) >= LATE + RATE {
                    pictures.clear();
                }
                let second = Second {
                    pictures,
                    sound: &ear[end.saturating_sub(HEARD)..end],
                    input: &input,
                    hold: held,
                };
                talk.step(second).await?;
                new -= RATE;
                waiting.fetch_sub(RATE, Ordering::AcqRel);
                // Whole seconds go, so that the encoder's frames stay where they are.
                let old = (ear.len() - new).saturating_sub(HEARD) / RATE * RATE;
                ear.drain(..old);
            }
        }
    }
    .await;
    reader.abort();
    r
}

/// What the voice has to do, in order with what the client is told.
enum Say {
    Listens(Unit),
    Speech(LiveStep, Unit),
    /// The end of a second in a conversation with tools.
    Committed(Unit),
}

/// A conversation that goes on.
struct Talk {
    st: Arc<AppState>,
    model: LiveModel,
    ear: Arc<ChatAudioEncoder>,
    /// Loaded with the first picture.
    eye: Option<Arc<VisionEncoder>>,
    live: Option<Live>,
    unit: usize,
    agent: bool,
    tools: Vec<ToolDef>,
    /// What the model has not been told yet.
    events: VecDeque<LiveEvent>,
    /// The number of the call that the model is making or made last, and its text.
    calls: usize,
    call: String,
    thought: String,
    /// Calls without a result.
    open_calls: Vec<String>,
    speaking: bool,
    tell: Arc<Teller>,
    /// Sound that the model has not heard, this second included.
    waiting: Arc<AtomicUsize>,
    say: std::sync::mpsc::Sender<Say>,
    /// The voice failed.
    failed: Arc<AtomicBool>,
    quiet: Arc<AtomicBool>,
    _going_on: Conversation,
}

impl Drop for Talk {
    fn drop(&mut self) {
        self.quiet.store(true, Ordering::Release);
        if let Some(live) = self.live.take() {
            let close = move |e: &mut ocak_engine::NativeEngine| {
                e.live_close(live);
                Ok(())
            };
            self.st.batcher.submit_step(&self.st, &self.model.entry.id, Box::new(close));
        }
    }
}

impl Talk {
    async fn start(
        st: &Arc<AppState>,
        model: &LiveModel,
        wish: &Wish,
        tell: &Arc<Teller>,
        waiting: &Arc<AtomicUsize>,
    ) -> Result<Self, Refusal> {
        let entry = &model.entry;
        let going_on = st.batcher.conversation();
        let voice = match (&model.voice, wish.speak) {
            (_, false) => None,
            (None, true) => {
                let e =
                    "there is no voice next to this model (folders `tts` and `token2wav-gguf`): send `\"generate_audio\": false` for text";
                return Err(Refusal::wrong(e));
            }
            (Some(dir), true) => {
                let seat = st.voices.seat();
                let seat = seat.ok_or_else(|| Refusal("server_busy", "two other replies are being spoken".into()))?;
                let voice = st.voices.get(entry, dir.clone(), wish.fast).await.map_err(Refusal::failed)?;
                Some((voice, seat))
            }
        };
        st.ensure_native(entry).await.map_err(Refusal::failed)?;
        let ear = st.ensure_audio(entry, &model.audio).await.map_err(Refusal::failed)?;
        let ear = ear.ok_or_else(|| Refusal::wrong("this model takes no audio input"))?;
        if ear.backend_name() == "cpu" {
            tracing::warn!("the audio encoder runs on the CPU: a live conversation will most likely not keep up");
        }
        let (system, agent) = (wish.prompt(), wish.agent);
        let live = on_engine(st, &entry.id, move |e| e.live_open(&system, agent, 0)).await?;
        let (say, todo) = std::sync::mpsc::channel();
        let failed = Arc::new(AtomicBool::new(false));
        let quiet = Arc::new(AtomicBool::new(false));
        tokio::task::spawn_blocking({
            let (tell, failed, quiet) = (Arc::clone(tell), Arc::clone(&failed), Arc::clone(&quiet));
            move || {
                let (voice, _seat) = voice.unzip();
                if let Err(e) = speak(voice.as_deref(), &todo, &tell, &quiet) {
                    tracing::warn!(error = %e, "speaking in a live conversation failed");
                    failed.store(true, Ordering::Release);
                }
            }
        });
        Ok(Self {
            st: Arc::clone(st),
            model: model.clone(),
            ear,
            eye: None,
            live: Some(live),
            unit: 0,
            agent: wish.agent,
            tools: wish.tools.clone(),
            events: VecDeque::new(),
            calls: 0,
            call: String::new(),
            thought: String::new(),
            open_calls: Vec::new(),
            speaking: false,
            tell: Arc::clone(tell),
            waiting: Arc::clone(waiting),
            say,
            failed,
            quiet,
            _going_on: going_on,
        })
    }

    async fn open_eye(&mut self) -> Result<Arc<VisionEncoder>, Refusal> {
        if let Some(e) = &self.eye {
            return Ok(Arc::clone(e));
        }
        let path = self.model.sight.as_ref();
        let path = path.ok_or_else(|| Refusal::wrong("pictures need MiniCPM-o-5_5-vision-F16.gguf next to the model"))?;
        let eye = self.st.ensure_vision(&self.model.entry, path).await.map_err(Refusal::failed)?;
        self.eye = Some(Arc::clone(&eye));
        tracing::info!("live conversation: the first picture came");
        Ok(eye)
    }

    /// Whether the model is in the middle of something, or waits for the result of a call.
    fn busy(&self) -> bool {
        self.speaking || !self.call.is_empty() || !self.events.is_empty() || !self.open_calls.is_empty()
    }

    async fn step(&mut self, second: Second<'_>) -> Result<(), Refusal> {
        let Second {
            pictures,
            sound,
            input,
            hold,
        } = second;
        if self.failed.load(Ordering::Acquire) {
            return Err(Refusal::failed("the voice failed; see the log of ocakd"));
        }
        let mut t0 = Instant::now();
        let mut sight = None;
        if !pictures.is_empty() {
            let eye = self.open_eye().await?;
            t0 = Instant::now();
            let look = move || {
                let frames = pictures.iter().map(|p| crate::vision::decode_rgb(p).map(crate::video::shrink));
                let frames = frames.collect::<Result<Vec<_>, String>>().map_err(Refusal::wrong)?;
                let times: Vec<f64> = (0..frames.len()).map(|i| i as f64).collect();
                eye.encode_video(&frames, &times, None).map_err(Refusal::failed)
            };
            sight = Some(Arc::new(tokio::task::spawn_blocking(look).await.map_err(Refusal::failed)??));
        }
        let looked = t0.elapsed();
        let (ear, sound) = (Arc::clone(&self.ear), sound.to_vec());
        let rows = tokio::task::spawn_blocking(move || ear.encode(&sound)).await;
        let mut rows = rows.map_err(Refusal::failed)?.map_err(Refusal::failed)?.main;
        let rows = rows.split_off(rows.len().saturating_sub(ROWS_PER_SECOND));
        let encoded = t0.elapsed() - looked;
        let events: Vec<LiveEvent> = self.events.iter().cloned().collect();
        let step = move |e: &mut ocak_engine::NativeEngine, live: &mut Live| e.live_step(live, sight, &rows, &events, hold);
        let step = self.live_job(step).await?;
        let positions = self.live.as_ref().map_or(0, Live::positions);
        self.st
            .tokens_generated_total
            .fetch_add(step.tokens.len() as u64, Ordering::Relaxed);
        if step.forgot {
            tracing::info!(positions, "live conversation: the oldest part was forgotten to make room");
        }
        let ms = |d: Duration| (d.as_secs_f64() * 1e4).round() / 10.0;
        let metrics = json!({
            "wall_clock_ms": ms(t0.elapsed()),
            "audio_encode_ms": ms(encoded),
            "vision_encode_ms": ms(looked),
            "p_speak": step.p_speak,
            "kv_cache_length": positions,
        });
        let mut unit = Unit {
            index: self.unit,
            input: input.clone(),
            metrics,
        };
        self.unit += 1;
        let told: Vec<LiveEvent> = self.events.drain(..step.told.min(self.events.len())).collect();
        for e in &told {
            if let LiveEvent::Result { call, .. } = e {
                self.open_calls.retain(|c| c != call);
            }
        }
        self.tell.began(&unit, &told);
        let listens = step.listens;
        self.speaking = !(listens || step.end_of_turn);
        let _ = self.say.send(match listens {
            true => Say::Listens(unit.clone()),
            false => Say::Speech(step, unit.clone()),
        });
        if self.agent {
            self.act(&unit, t0, if listens { MOST_SILENT } else { MOST_SILENT_SPEAKING })
                .await?;
            unit.metrics["wall_clock_ms"] = json!(ms(t0.elapsed()));
            let _ = self.say.send(Say::Committed(unit));
        }
        Ok(())
    }

    /// The silent part of a second: the model thinks or makes calls, while its voice already speaks.
    async fn act(&mut self, unit: &Unit, t0: Instant, most: usize) -> Result<(), Refusal> {
        let mut left = most;
        loop {
            let now = left.min(SILENT_AT_ONCE);
            let part = self.live_job(move |e, live| e.live_silent(live, now)).await?;
            left -= now;
            self.st.tokens_generated_total.fetch_add(now as u64, Ordering::Relaxed);
            self.acted(unit, &part);
            if let Some(end) = part.end {
                self.tell.rests(unit, end);
                return Ok(());
            }
            let late = t0.elapsed() >= SILENT_UNTIL && self.waiting.load(Ordering::Acquire) >= 2 * RATE;
            if left == 0 || late {
                if let Some(live) = &mut self.live {
                    live.live_silent_stop();
                }
                self.tell.rests(unit, "budget_reached");
                return Ok(());
            }
        }
    }

    fn acted(&mut self, unit: &Unit, part: &SilentPart) {
        for p in &part.pieces {
            let (of_call, text) = match p.kind {
                Silent::Call => (true, &mut self.call),
                Silent::Think => (false, &mut self.thought),
            };
            if p.begins {
                text.clear();
                self.calls += usize::from(of_call);
            }
            text.push_str(&p.text);
            let id = format!("call_{}", self.calls);
            self.tell.silent(unit, p, &id, &self.thought);
            if !p.ends {
                continue;
            }
            if !of_call {
                tracing::debug!(thought = self.thought, "live conversation");
                self.thought.clear();
                continue;
            }
            let wire = std::mem::take(&mut self.call);
            let call = call_of(&wire, &self.tools);
            match &call {
                Ok(_) => self.open_calls.push(id.clone()),
                // Nobody else answers this one.
                Err(e) => self.events.push_back(LiveEvent::Result {
                    call: id.clone(),
                    content: format!("Error: {e}"),
                }),
            }
            self.tell.called(unit, &Call { id, call, wire });
        }
    }

    /// Runs `f` with the conversation on the engine. It comes back also after an error, for its place in the context.
    async fn live_job<T: Send + 'static>(
        &mut self,
        f: impl FnOnce(&mut ocak_engine::NativeEngine, &mut Live) -> Result<T, EngineError> + Send + 'static,
    ) -> Result<T, Refusal> {
        let mut live = self.live.take().ok_or_else(|| Refusal::failed("the conversation is over"))?;
        let done = on_engine(&self.st, &self.model.entry.id, move |e| {
            let r = f(e, &mut live);
            let lost = r.as_ref().is_err_and(EngineError::is_device_lost);
            match (r, lost) {
                (Err(e), true) => Err(e),
                (r, _) => Ok((live, r)),
            }
        });
        let (live, r) = done.await?;
        self.live = Some(live);
        r.map_err(Refusal::failed)
    }
}

/// The name and the arguments of a call.
fn call_of(wire: &str, tools: &[ToolDef]) -> Result<(String, Value), String> {
    let (_, calls) = parse_tool_calls(wire, "call_", ToolDialect::MiniCpm5, tools);
    let call = calls.into_iter().next().ok_or("this is not a function call in the format above")?;
    match tools.iter().any(|t| t.name == call.name) {
        true => Ok((call.name, call.arguments)),
        false => {
            let names: Vec<&str> = tools.iter().map(|t| t.name.as_str()).collect();
            Err(format!("there is no function `{}`; there are: {}", call.name, names.join(", ")))
        }
    }
}

/// Runs `f` on the engine of `model`, between the tokens of other replies.
async fn on_engine<T: Send + 'static>(
    st: &Arc<AppState>,
    model: &str,
    f: impl FnOnce(&mut ocak_engine::NativeEngine) -> Result<T, EngineError> + Send + 'static,
) -> Result<T, Refusal> {
    let (tx, rx) = oneshot::channel::<Result<T, Refusal>>();
    let step = move |e: &mut ocak_engine::NativeEngine| match f(e) {
        Ok(v) => {
            let _ = tx.send(Ok(v));
            Ok(())
        }
        Err(e) => {
            let _ = tx.send(Err(match &e {
                EngineError::Context(m) => Refusal::wrong(m),
                e => Refusal::failed(e),
            }));
            Err(e)
        }
    };
    st.batcher.submit_step(st, model, Box::new(step));
    match rx.await {
        Ok(r) => r,
        Err(_) => Err(Refusal("model_unloaded", "the model was unloaded".into())),
    }
}

/// Tells the client what the model said in each second, and speaks it.
fn speak(voice: Option<&Voice>, todo: &std::sync::mpsc::Receiver<Say>, tell: &Teller, quiet: &AtomicBool) -> Result<(), EngineError> {
    let mut speech = None;
    for (n, say) in todo.iter().enumerate() {
        if quiet.load(Ordering::Acquire) {
            return Ok(());
        }
        let (step, unit) = match say {
            Say::Listens(unit) => {
                tell.listens(&unit);
                continue;
            }
            Say::Committed(unit) => {
                tell.committed(&unit);
                continue;
            }
            Say::Speech(s, unit) => (s, unit),
        };
        if voice.is_none() || !step.text.is_empty() {
            tell.text(&unit, &step.text, step.end_of_turn);
        }
        if let Some(voice) = voice {
            let sampling = || Sampling {
                seed: n as u64 + 1,
                ..Default::default()
            };
            let s = match &mut speech {
                Some(s) => s,
                none => none.insert(voice.speech.start(sampling())?),
            };
            let audio = s.live(&step.tokens, &step.hidden, step.end_of_turn)?;
            if step.end_of_turn {
                speech = None;
            }
            if !audio.is_empty() || step.end_of_turn {
                tell.audio(&unit, &audio, step.end_of_turn);
            }
        }
        let reason = match step.end_of_turn {
            true => "turn_eos",
            false if step.text.is_empty() => "tts_pad",
            false => "slot_eos",
        };
        tell.spoke(&unit, reason);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sessions_are_described_as_at_openbmb() {
        let plain = wish(&Value::Null).unwrap();
        assert_eq!((plain.system.as_str(), plain.speak), (SYSTEM_PROMPT, true));
        assert_eq!(wish(&json!({"system_prompt": "Be brief."})).unwrap().system, "Be brief.");
        assert_eq!(wish(&json!({"system_prompt": " "})).unwrap().system, SYSTEM_PROMPT);
        let segments = json!({"system": {"segments": [{"kind": "text", "text": "A"}, {"kind": "audio"}, {"text": "B"}]}});
        assert_eq!(wish(&segments).unwrap().system, "A\nB");
        let w = wish(&json!({"instructions": "Hi", "generate_audio": false, "voice": "fast"})).unwrap();
        assert_eq!((w.system.as_str(), w.speak, w.fast), ("Hi", false, true));
        assert!(!w.agent && wish(&json!({"tools": [{}]})).is_err());
        let w = wish(&json!({"fc_duplex": true, "tools": []})).unwrap();
        assert_eq!((w.agent, w.prompt().as_str()), (true, AGENT_PROMPT));
        let tool = json!({"type": "function", "function": {"name": "f", "parameters": {"type": "object"}, "strict": null}});
        let w = wish(&json!({"system_prompt": "A", "tools": [tool]})).unwrap();
        assert!(w.agent);
        let own = w.prompt();
        let own = own.strip_prefix(AGENT_PROMPT).unwrap();
        let want = "\n\nA\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n\
            [{\"type\": \"function\", \"function\": {\"name\": \"f\", \"parameters\": {\"type\": \"object\"}}}]\n</tools>\n\n\
            Tool usage guidelines:\n- You may";
        assert!(own.starts_with(want), "{own}");
        let theirs = "Speak in the ai_spoken_slot.";
        assert_eq!(wish(&json!({"system_prompt": theirs, "fc_duplex": true})).unwrap().system, theirs);
        assert!(!wish(&json!({"tools": [tool], "fc_duplex": false})).unwrap().agent);
        assert!(wish(&json!("x")).is_err());
    }

    #[test]
    fn clients_are_told_apart() {
        let q = |mode: Option<&str>| Params {
            model: None,
            mode: mode.map(String::from),
        };
        let of = |name: &'static str, v: &'static str| HeaderMap::from_iter([(name.parse().unwrap(), v.parse().unwrap())]);
        let protocol = "sec-websocket-protocol";
        assert_eq!(who(&of(protocol, "map.realtime, map-api-key.x"), &q(None)), Some(Dialect::Plain));
        assert_eq!(who(&HeaderMap::new(), &q(Some("audio"))), Some(Dialect::Plain));
        let openai = |beta| Some(Dialect::OpenAi { beta });
        assert_eq!(who(&of(protocol, "realtime, openai-insecure-api-key.x"), &q(None)), openai(false));
        assert_eq!(who(&of("openai-beta", "realtime=v1"), &q(None)), openai(true));
        assert_eq!(who(&HeaderMap::new(), &q(None)), None);
    }

    #[test]
    fn calls_are_read_with_the_tools_in_mind() {
        let tools = crate::tools::extract_openai_tools(&[json!({"name": "f", "parameters": {"type": "object",
            "properties": {"n": {"type": "integer"}, "s": {"type": "string"}}}})]);
        let wire = "<function name=\"f\"><param name=\"n\">3</param><param name=\"s\">3</param></function>";
        assert_eq!(call_of(wire, &tools), Ok(("f".into(), json!({"n": 3, "s": "3"}))));
        assert!(call_of(&wire.replace("\"f\"", "\"g\""), &tools)
            .unwrap_err()
            .contains("there are: f"));
        assert!(call_of("nothing", &tools).is_err());
    }

    #[test]
    fn results_come_whole_or_in_pieces() {
        let (out, _rx) = mpsc::unbounded_channel();
        let tell = Teller::new(out, Dialect::Tools, true);
        let mut r = Reader {
            openai: None,
            agent: true,
            sees: true,
            parts: Vec::new(),
        };
        let mut read = |m: Value| r.read(&m, &tell).map_err(|e| e.1);
        let result = |o: Vec<Order>| match o.into_iter().next() {
            Some(Order::Event(LiveEvent::Result { call, content })) => (call, content),
            _ => panic!("no result"),
        };
        let whole = read(json!({"type": "input.tool_result", "tool_call_id": "a", "content": {"x": 1}}))
            .unwrap()
            .unwrap();
        assert_eq!(result(whole), ("a".into(), "{\"x\": 1}".into()));
        for d in ["4", "2"] {
            assert!(read(json!({"type": "input.tool_result.delta", "tool_call_id": "a", "delta": d}))
                .unwrap()
                .unwrap()
                .is_empty());
        }
        let done = read(json!({"type": "input.tool_result.done", "tool_call_id": "a"}))
            .unwrap()
            .unwrap();
        assert_eq!(result(done), ("a".into(), "42".into()));
        assert!(read(json!({"type": "session.close"})).unwrap().is_none());
        assert!(
            matches!(shorter(LiveEvent::News("ğ1".repeat(MOST_EVENT))), LiveEvent::News(s) if s.len() <= MOST_EVENT && s.len() > MOST_EVENT - 3)
        );
        assert!(read(json!({"type": "input.tool_result", "content": "x"})).is_err());
        assert!(read(json!({"type": "input.standalone_event", "content": ""})).is_err());
        r.agent = false;
        assert!(r.read(&json!({"type": "input.standalone_event", "content": "x"}), &tell).is_err());
    }

    #[test]
    fn sound_comes_as_floats_or_wav() {
        let b64 = |b: &[u8]| base64::engine::general_purpose::STANDARD.encode(b);
        let floats: Vec<u8> = [0.5f32, -2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(sound(&json!({"audio": b64(&floats)})), Ok(vec![0.5, -1.0]));
        assert_eq!(sound(&json!({"audio_base64": b64(&floats)})), Ok(vec![0.5, -1.0]));
        let wav = ocak_engine::audio::tts::wav(&[0.0; 2400]);
        assert_eq!(sound(&json!({"audio": b64(&wav)})).unwrap().len(), 1600);
        for bad in [
            json!({}),
            json!({"audio": ""}),
            json!({"audio": "?"}),
            json!({"audio": b64(&floats[..5])}),
            json!({"audio": b64(&f32::NAN.to_le_bytes())}),
        ] {
            assert!(sound(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn pictures_come_as_base64_or_data_urls() {
        let of = |v: Value| pictures(&json!({"video_frames": v}));
        assert_eq!(pictures(&json!({})), Ok(vec![]));
        assert_eq!(of(json!([])), Ok(vec![]));
        assert_eq!(
            of(json!(["QUI=", "data:image/png;base64,QUI="])),
            Ok(vec![b"AB".to_vec(), b"AB".to_vec()])
        );
        for bad in [json!("QUI="), json!([1]), json!(["?"]), json!(vec!["QUI="; 5])] {
            assert!(of(bad.clone()).is_err(), "{bad}");
        }
    }
}
