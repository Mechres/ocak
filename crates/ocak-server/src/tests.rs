//! Server tests (end-to-end ones need models in ~/models and a GPU).
use crate::*;
use axum::http::StatusCode;
use axum::Router;
use ocak_engine::{GenRequest, SamplerParams};
use ocak_sysfs::ModelResidencyState;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
/// The GPU tests check global VRAM / share one device: run them one at a time even under the default
/// parallel test runner.
static GPU_TEST_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[test]
fn loopback_host_and_origin_are_strict() {
    for h in ["localhost", "localhost:8080", "127.0.0.1:1", "[::1]", "[::1]:443", "LocalHost:80"] {
        assert!(crate::is_loopback_host(h), "{h}");
    }
    for h in [
        "evil.example",
        "localhost.evil",
        "localhost:80@evil.example",
        "[::1]junk",
        "[::1]:",
        "127.0.0.1:x",
        "::1",
    ] {
        assert!(!crate::is_loopback_host(h), "{h}");
    }
    assert!(crate::is_loopback_origin("http://localhost:3000"));
    assert!(!crate::is_loopback_origin("http://localhost:80@evil.example"));
    assert!(!crate::is_loopback_origin("null"));
    // Same port as the Host only: a page on another local port is cross-origin.
    assert!(crate::origin_matches_host("http://127.0.0.1:8090", "127.0.0.1:8090"));
    assert!(crate::origin_matches_host("http://localhost:8090", "127.0.0.1:8090"));
    assert!(crate::origin_matches_host("http://localhost", "localhost"));
    assert!(crate::origin_matches_host("http://[::1]:8090", "[::1]:8090"));
    assert!(!crate::origin_matches_host("http://localhost:3000", "127.0.0.1:8090"));
    assert!(!crate::origin_matches_host("https://localhost", "localhost"));
    assert!(!crate::origin_matches_host("http://evil.example:8090", "127.0.0.1:8090"));
}

#[tokio::test]
async fn loopback_security_middleware_enforces_host_and_auth() {
    let cfg = ServerConfig {
        api_key: Some("secret-key".into()),
        allow_remote_host: false,
        ..Default::default()
    };
    let app = build_router(AppState::new(cfg));

    // Missing Host header fails closed on loopback mode.
    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::FORBIDDEN);

    // /metrics requires API key when configured; lowercase "bearer" is accepted.
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .header("host", "127.0.0.1")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .header("host", "127.0.0.1")
                .header("authorization", "bearer secret-key")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
}

use axum::body::Body;
use axum::http::Request;
use http_body_util::BodyExt;
use tower::ServiceExt;

async fn call(app: &Router, method: &str, uri: &str, body: Option<Value>) -> (StatusCode, String) {
    let req = match body {
        Some(v) => Request::builder()
            .method(method)
            .uri(uri)
            .header("host", "127.0.0.1")
            .header("content-type", "application/json")
            .body(Body::from(v.to_string()))
            .unwrap(),
        None => Request::builder()
            .method(method)
            .uri(uri)
            .header("host", "127.0.0.1")
            .body(Body::empty())
            .unwrap(),
    };
    let resp = app.clone().oneshot(req).await.unwrap();
    let st = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (st, String::from_utf8_lossy(&bytes).into_owned())
}

fn find_test_tinyllama() -> Option<PathBuf> {
    let home = std::env::var("HOME").ok()?;
    let candidates = [
        PathBuf::from(&home).join("models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"),
        PathBuf::from(&home).join("Projeler/mergen/models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"),
    ];
    candidates.into_iter().find(|p| p.exists())
}

#[tokio::test]
async fn end_to_end_openai_anthropic_embeddings_radix_kv_and_warm_sleep() {
    let _gpu = GPU_TEST_LOCK.lock().await;
    let Some(model_path) = find_test_tinyllama() else {
        return;
    };
    let mut cfg = ServerConfig {
        sleep_idle_seconds: 2,
        ..Default::default()
    };
    if let Some(dir) = model_path.parent() {
        if !cfg.models_dirs.iter().any(|d| d == dir) {
            cfg.models_dirs.push(dir.to_path_buf());
        }
    }
    let state = AppState::new(cfg);
    state.spawn_watchdog();
    let app = build_router(state.clone());

    // 1. /v1/models & /ui & /metrics
    let (st, body) = call(&app, "GET", "/v1/models", None).await;
    assert_eq!(st, StatusCode::OK);
    let models: Value = serde_json::from_str(&body).unwrap();
    assert!(models["data"].as_array().unwrap().len() >= 2);
    // `ocak.max_ctx` is the served context of the resident model (null for the others).
    assert!(models["data"][0]["ocak"].get("max_ctx").is_some());
    let (st_ui, ui_html) = call(&app, "GET", "/ui", None).await;
    assert_eq!(st_ui, StatusCode::OK);
    assert!(ui_html.contains("Message Ocak") && ui_html.contains("/v1/chat/completions"));

    // 2. Turn 1: OpenAI chat completion
    let sys_msg = "You are a helpful, concise computer architecture assistant answering questions accurately in English.";
    let (st1, b1) = call(
        &app,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "tinyllama-1.1b-chat-v1.0.Q4_K_M",
            "max_tokens": 20,
            "temperature": 0.0,
            "messages": [
                { "role": "system", "content": sys_msg },
                { "role": "user", "content": "What is the capital of France?" }
            ]
        })),
    )
    .await;
    assert_eq!(st1, StatusCode::OK, "{b1}");
    let j1: Value = serde_json::from_str(&b1).unwrap();
    let reply1 = j1["choices"][0]["message"]["content"].as_str().unwrap().to_string();
    println!("Turn 1: {:?} | timings: {}", reply1, j1["timings"]);

    // 3. Turn 2: Same prefix -> Radix KV prefix cache hit (cache_n >= 16)
    let (st2, b2) = call(
        &app,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "tinyllama-1.1b-chat-v1.0.Q4_K_M",
            "max_tokens": 16,
            "temperature": 0.0,
            "messages": [
                { "role": "system", "content": sys_msg },
                { "role": "user", "content": "What is the capital of France?" },
                { "role": "assistant", "content": reply1 },
                { "role": "user", "content": "And Spain?" }
            ]
        })),
    )
    .await;
    assert_eq!(st2, StatusCode::OK, "{b2}");
    let j2: Value = serde_json::from_str(&b2).unwrap();
    let cache_n = j2["timings"]["cache_n"].as_u64().unwrap();
    println!("Turn 2: {:?} | cache_n={cache_n}", j2["choices"][0]["message"]["content"]);
    assert!(cache_n >= 16, "expected Radix KV prefix hit >= 16, got {cache_n}");

    // 4. OpenAI streaming SSE
    let (st_sse, sse_body) = call(
        &app,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "tinyllama-1.1b-chat-v1.0.Q4_K_M",
            "stream": true,
            "max_tokens": 8,
            "temperature": 0.0,
            "messages": [{ "role": "user", "content": "Hi" }]
        })),
    )
    .await;
    assert_eq!(st_sse, StatusCode::OK);
    assert!(sse_body.contains("chat.completion.chunk") && sse_body.contains("data: [DONE]"));

    // 5. Anthropic /v1/messages streaming SSE
    let (st_ant, ant_body) = call(
        &app,
        "POST",
        "/v1/messages",
        Some(json!({
            "model": "tinyllama-1.1b-chat-v1.0.Q4_K_M",
            "stream": true,
            "max_tokens": 10,
            "temperature": 0.0,
            "messages": [{ "role": "user", "content": "Say hello." }]
        })),
    )
    .await;
    assert_eq!(st_ant, StatusCode::OK);
    assert!(ant_body.contains("event: message_start"));
    assert!(ant_body.contains("event: content_block_delta"));
    assert!(ant_body.contains("event: message_stop"));

    // 5b. Security: Host-header DNS rebinding guard + optional API key check
    let bad_host = Request::builder()
        .method("GET")
        .uri("/v1/models")
        .header("host", "evil.example.com:8090")
        .body(Body::empty())
        .unwrap();
    assert_eq!(app.clone().oneshot(bad_host).await.unwrap().status(), StatusCode::FORBIDDEN);

    let bad_origin = Request::builder()
        .method("POST")
        .uri("/v1/ocak/models/foo/sleep")
        .header("host", "127.0.0.1")
        .header("origin", "https://evil.example.com")
        .body(Body::empty())
        .unwrap();
    assert_eq!(app.clone().oneshot(bad_origin).await.unwrap().status(), StatusCode::FORBIDDEN);

    let auth_cfg = ServerConfig {
        api_key: Some("secret-test-key".into()),
        ..Default::default()
    };
    let auth_app = build_router(AppState::new(auth_cfg));
    let no_key = Request::builder()
        .method("GET")
        .uri("/v1/models")
        .header("host", "127.0.0.1")
        .body(Body::empty())
        .unwrap();
    assert_eq!(auth_app.clone().oneshot(no_key).await.unwrap().status(), StatusCode::UNAUTHORIZED);
    let ok_key = Request::builder()
        .method("GET")
        .uri("/v1/models")
        .header("host", "127.0.0.1")
        .header("authorization", "Bearer secret-test-key")
        .body(Body::empty())
        .unwrap();
    assert_eq!(auth_app.clone().oneshot(ok_key).await.unwrap().status(), StatusCode::OK);

    // 6. /v1/embeddings L2 norm == 1.0
    let (st_emb, emb_body) = call(
        &app,
        "POST",
        "/v1/embeddings",
        Some(json!({ "model": "tinyllama-1.1b-chat-v1.0.Q4_K_M", "input": "paged attention" })),
    )
    .await;
    assert_eq!(st_emb, StatusCode::OK);
    let jemb: Value = serde_json::from_str(&emb_body).unwrap();
    let vec = jemb["data"][0]["embedding"].as_array().unwrap();
    let norm = vec.iter().map(|v| v.as_f64().unwrap().powi(2)).sum::<f64>().sqrt();
    println!("Embeddings: dim={}, L2 norm={norm:.6}", vec.len());
    assert!((norm - 1.0).abs() < 1e-4);

    // 6b. Continuous multi-slot batching: 3 concurrent /v1/chat/completions decoded together!
    let r_a = call(
        &app,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "tinyllama-1.1b-chat-v1.0.Q4_K_M",
            "max_tokens": 16,
            "temperature": 0.0,
            "messages": [{ "role": "user", "content": "What is 2 + 2?" }]
        })),
    );
    let r_b = call(
        &app,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "tinyllama-1.1b-chat-v1.0.Q4_K_M",
            "max_tokens": 16,
            "temperature": 0.0,
            "messages": [{ "role": "user", "content": "Name one planet." }]
        })),
    );
    let r_c = call(
        &app,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "tinyllama-1.1b-chat-v1.0.Q4_K_M",
            "max_tokens": 16,
            "temperature": 0.0,
            "messages": [{ "role": "user", "content": "Say hello." }]
        })),
    );
    let ((sa, ba), (sb, bb), (sc, bc)) = tokio::join!(r_a, r_b, r_c);
    assert_eq!(sa, StatusCode::OK, "{ba}");
    assert_eq!(sb, StatusCode::OK, "{bb}");
    assert_eq!(sc, StatusCode::OK, "{bc}");
    let ja: Value = serde_json::from_str(&ba).unwrap();
    let jb: Value = serde_json::from_str(&bb).unwrap();
    let jc: Value = serde_json::from_str(&bc).unwrap();
    assert!(!ja["choices"][0]["message"]["content"].as_str().unwrap_or("").is_empty());
    assert!(!jb["choices"][0]["message"]["content"].as_str().unwrap_or("").is_empty());
    assert!(!jc["choices"][0]["message"]["content"].as_str().unwrap_or("").is_empty());

    // 7. WarmSleep idle teardown & RX 6700 XT power/VRAM release + automatic wake
    let vram_active = state.status_snapshot().await.gpu.map(|g| g.vram_used_bytes).unwrap_or(0);
    // Idle timeout (2 s) + the periodic check + engine teardown: poll instead of a fixed sleep.
    let sleep_deadline = Instant::now() + Duration::from_secs(30);
    let snap_sleep = loop {
        tokio::time::sleep(Duration::from_millis(500)).await;
        let snap = state.status_snapshot().await;
        let asleep = snap
            .models
            .iter()
            .any(|m| m.id == "tinyllama-1.1b-chat-v1.0.Q4_K_M" && m.residency == ModelResidencyState::WarmSleep);
        if asleep || Instant::now() > sleep_deadline {
            break snap;
        }
    };
    let mstate = snap_sleep
        .models
        .iter()
        .find(|m| m.id == "tinyllama-1.1b-chat-v1.0.Q4_K_M")
        .unwrap()
        .residency;
    let vram_sleep = snap_sleep.gpu.map(|g| g.vram_used_bytes).unwrap_or(0);
    let pwr_sleep = snap_sleep.gpu.map(|g| g.power_watts).unwrap_or(0.0);
    println!(
        "WarmSleep: state={mstate:?}, VRAM {:.2} -> {:.2} GiB, Power={pwr_sleep:.1} W",
        vram_active as f64 / (1u64 << 30) as f64,
        vram_sleep as f64 / (1u64 << 30) as f64
    );
    assert_eq!(mstate, ModelResidencyState::WarmSleep);
    assert!(vram_sleep < vram_active, "expected VRAM to drop after WarmSleep");

    // Wake automatically on next request
    let t_w = Instant::now();
    let (st_w, bw) = call(
        &app,
        "POST",
        "/v1/completions",
        Some(json!({ "model": "tinyllama-1.1b-chat-v1.0.Q4_K_M", "prompt": "Hello", "max_tokens": 4, "temperature": 0.0 })),
    )
    .await;
    assert_eq!(st_w, StatusCode::OK, "{bw}");
    println!("Auto-wake completed in {:.0} ms", t_w.elapsed().as_secs_f64() * 1000.0);
}

#[tokio::test]
async fn slow_sse_does_not_stall_batch_and_swap_queues_cleanly() {
    let _gpu = GPU_TEST_LOCK.lock().await;
    let Some(tiny) = find_test_tinyllama() else {
        return;
    };
    let mut cfg = ServerConfig::default();
    if let Some(dir) = tiny.parent() {
        if !cfg.models_dirs.iter().any(|d| d == dir) {
            cfg.models_dirs.push(dir.to_path_buf());
        }
    }
    let state = AppState::new(cfg);
    let entry_tiny = state.find_model("tinyllama-1.1b-chat-v1.0.Q4_K_M").unwrap();
    state.ensure_native(&entry_tiny).await.unwrap();

    // 1. Slow SSE client (capacity 1, never read) + healthy batched client
    let (slow_tx, _slow_rx_never_read) = mpsc::channel::<String>(1);
    let (slow_done_tx, slow_done_rx) = tokio::sync::oneshot::channel();
    let (fast_done_tx, fast_done_rx) = tokio::sync::oneshot::channel();
    state.batcher.submit(
        Arc::clone(&state),
        batch::BatchJob {
            model_id: entry_tiny.id.clone(),
            greq: GenRequest {
                prompt: "Count to twenty: 1, 2, 3,".into(),
                parse_special: false,
                max_tokens: 24,
                sampler: SamplerParams {
                    temperature: 0.0,
                    ..Default::default()
                },
                stop: Vec::new(),
                json_mode: false,
                json_schema: None,
                logprobs: None,
                thinking: None,
                images: Vec::new(),
            },
            token_tx: Some(slow_tx),
            lp_tx: None,
            done_tx: slow_done_tx,
        },
    );
    state.batcher.submit(
        Arc::clone(&state),
        batch::BatchJob {
            model_id: entry_tiny.id.clone(),
            greq: GenRequest {
                prompt: "The capital of France is".into(),
                parse_special: false,
                max_tokens: 8,
                sampler: SamplerParams {
                    temperature: 0.0,
                    ..Default::default()
                },
                stop: Vec::new(),
                json_mode: false,
                json_schema: None,
                logprobs: None,
                thinking: None,
                images: Vec::new(),
            },
            token_tx: None,
            lp_tx: None,
            done_tx: fast_done_tx,
        },
    );
    let fast_res = tokio::time::timeout(Duration::from_secs(15), fast_done_rx)
        .await
        .expect("healthy slot stalled by slow SSE client")
        .unwrap()
        .unwrap();
    assert!(!fast_res.text.is_empty());
    let _ = slow_done_rx.await;

    // 2. Graceful model swap when queued job targets a different model
    if let Some(lfm) = state.find_model("LFM3-1.7B") {
        let (swap_done_tx, swap_done_rx) = tokio::sync::oneshot::channel();
        state.batcher.submit(
            Arc::clone(&state),
            batch::BatchJob {
                model_id: lfm.id.clone(),
                greq: GenRequest {
                    prompt: "Hello".into(),
                    parse_special: false,
                    max_tokens: 6,
                    sampler: SamplerParams {
                        temperature: 0.0,
                        ..Default::default()
                    },
                    stop: Vec::new(),
                    json_mode: false,
                    json_schema: None,
                    logprobs: None,
                    thinking: None,
                    images: Vec::new(),
                },
                token_tx: None,
                lp_tx: None,
                done_tx: swap_done_tx,
            },
        );
        let swap_res = tokio::time::timeout(Duration::from_secs(30), swap_done_rx)
            .await
            .expect("model swap timed out")
            .unwrap()
            .expect("graceful model swap failed");
        assert!(!swap_res.text.is_empty());
    }
}

/// Bodies above axum's 2 MB extractor default (long audio uploads, very large prompts) reach the
/// handler instead of failing with 413.
#[tokio::test]
async fn loopback_large_bodies_reach_handlers() {
    let app = build_router(AppState::new(ServerConfig {
        api_key: None,
        allow_remote_host: false,
        ..Default::default()
    }));
    let big = format!(
        r#"{{"model":"no-such-model","max_tokens":1,"messages":[{{"role":"user","content":"{}"}}]}}"#,
        "a".repeat(3 << 20)
    );
    let resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages/count_tokens")
                .header("host", "127.0.0.1")
                .header("content-type", "application/json")
                .body(Body::from(big))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        resp.status(),
        StatusCode::NOT_FOUND,
        "3 MB body must reach the handler (unknown model -> 404)"
    );
}

/// Bridge / fleet relay: all request fields are forwarded, replies carry a JSON content type,
/// and a client that asked for `stream: true` gets SSE with the same content.
#[tokio::test]
async fn loopback_upstream_relay_forwards_fields_and_restreams() {
    let req: ChatReq = serde_json::from_value(serde_json::json!({
        "model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": true,
        "max_tokens": 7, "temperature": 0.2, "stop": ["END"], "tools": [{"type": "function", "function": {"name": "f"}}],
        "tool_choice": "required", "stream_options": {"include_usage": true}
    }))
    .unwrap();
    let b = upstream_chat_body(&req, "bridge-model");
    assert_eq!(b["model"], "bridge-model");
    assert_eq!(b["stream"], false);
    assert_eq!(b["max_tokens"], 7);
    assert_eq!(b["stop"][0], "END");
    assert_eq!(b["tools"][0]["function"]["name"], "f");
    assert_eq!(b["tool_choice"], "required");
    assert!(b.get("top_k").is_none(), "unset fields are not sent");
    let bs = crate::routes::upstream_chat_body_with(&req, "bridge-model", true);
    assert_eq!(bs["stream"], true);
    assert_eq!(bs["stream_options"]["include_usage"], true);

    let upstream = serde_json::json!({
        "id": "x", "model": "bridge-model", "created": 1,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": null,
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
            "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
    });
    let bytes = serde_json::to_vec(&upstream).unwrap();
    let plain = upstream_chat_response(200, bytes.clone(), false, false);
    assert_eq!(plain.headers()["content-type"], "application/json");
    let sse = upstream_chat_response(200, bytes, true, true);
    assert!(sse.headers()["content-type"].to_str().unwrap().starts_with("text/event-stream"));
    let body = String::from_utf8(axum::body::to_bytes(sse.into_body(), 1 << 20).await.unwrap().to_vec()).unwrap();
    assert!(body.contains("\"tool_calls\":[{"), "{body}");
    assert!(body.contains("\"index\":0"));
    assert!(body.contains("\"finish_reason\":\"tool_calls\""));
    assert!(body.contains("\"usage\""));
    assert!(body.trim_end().ends_with("data: [DONE]"));
}

#[test]
fn image_parts_and_seed_helpers() {
    use crate::routes::{has_image_parts, sampler_seed};
    let img = vec![
        json!({ "role": "user", "content": [ { "type": "text", "text": "hi" }, { "type": "image_url", "image_url": { "url": "data:image/png;base64,AAAA" } } ] }),
    ];
    assert!(has_image_parts(&img));
    let anth = vec![json!({ "role": "user", "content": [ { "type": "image", "source": { "type": "base64", "data": "AAAA" } } ] })];
    assert!(has_image_parts(&anth));
    let audio =
        vec![json!({ "role": "user", "content": [ { "type": "input_audio", "input_audio": { "data": "AAAA", "format": "wav" } } ] })];
    assert!(has_image_parts(&audio));
    let text = vec![
        json!({ "role": "user", "content": [ { "type": "text", "text": "hi" } ] }),
        json!({ "role": "user", "content": "plain" }),
    ];
    assert!(!has_image_parts(&text));
    assert_eq!(sampler_seed(None), 0);
    assert_eq!(sampler_seed(Some(0)), 1);
    assert_eq!(sampler_seed(Some(42)), 42);
}

/// Seeds make sampled replies reproducible, `n` returns several choices, and unsupported inputs
/// fail loudly. Skips without the model.
#[tokio::test]
async fn openai_seed_n_and_unsupported_inputs() {
    let _gpu = GPU_TEST_LOCK.lock().await;
    let home = std::env::var("HOME").unwrap_or_default();
    let model_path = PathBuf::from(&home).join("models/minicpm5-2b-abliterated-Q4_K_M.gguf");
    if !model_path.exists() {
        return;
    }
    let mut cfg = ServerConfig::default();
    cfg.models_dirs.push(model_path.parent().unwrap().to_path_buf());
    let app = build_router(AppState::new(cfg));
    let model = "minicpm5-2b-abliterated-Q4_K_M";
    let chat = |extra: Value| {
        let mut b = json!({ "model": model, "max_tokens": 12, "messages": [ { "role": "user", "content": "Write one word." } ] });
        for (k, v) in extra.as_object().unwrap() {
            b[k] = v.clone();
        }
        b
    };

    let (st, body) = call(
        &app,
        "POST",
        "/v1/chat/completions",
        Some(chat(json!({
            "messages": [ { "role": "user", "content": [ { "type": "image_url", "image_url": { "url": "data:image/png;base64,AAAA" } } ] } ]
        }))),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{body}");
    assert!(body.contains("image"), "{body}");

    let (st, _) = call(&app, "POST", "/v1/chat/completions", Some(chat(json!({ "n": 2, "stream": true })))).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    let req = chat(json!({ "n": 3, "temperature": 1.0, "seed": 7 }));
    let (st, a) = call(&app, "POST", "/v1/chat/completions", Some(req.clone())).await;
    assert_eq!(st, StatusCode::OK, "{a}");
    let (_, b) = call(&app, "POST", "/v1/chat/completions", Some(req)).await;
    let (ja, jb): (Value, Value) = (serde_json::from_str(&a).unwrap(), serde_json::from_str(&b).unwrap());
    let texts = |j: &Value| {
        j["choices"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["message"]["content"].as_str().unwrap().to_string())
            .collect::<Vec<_>>()
    };
    assert_eq!(texts(&ja).len(), 3);
    assert_eq!(texts(&ja), texts(&jb), "same seed must reproduce every choice");
    let idx: Vec<u64> = ja["choices"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["index"].as_u64().unwrap())
        .collect();
    assert_eq!(idx, vec![0, 1, 2]);
}

/// `response_format: json_schema` constrains the reply to the schema; a schema the compiler cannot
/// express is a 400. Skips without the model.
#[tokio::test]
async fn openai_json_schema_is_enforced() {
    let _gpu = GPU_TEST_LOCK.lock().await;
    let home = std::env::var("HOME").unwrap_or_default();
    let model_path = PathBuf::from(&home).join("models/minicpm5-2b-abliterated-Q4_K_M.gguf");
    if !model_path.exists() {
        return;
    }
    let mut cfg = ServerConfig::default();
    cfg.models_dirs.push(model_path.parent().unwrap().to_path_buf());
    let app = build_router(AppState::new(cfg));
    let schema = json!({
        "type": "object",
        "properties": {
            "city": { "enum": ["Paris", "Rome", "Oslo"] },
            "population_millions": { "type": "number" },
            "capital": { "type": "boolean" }
        },
        "required": ["city", "population_millions", "capital"]
    });
    let body = |schema: Value| {
        json!({
            "model": "minicpm5-2b-abliterated-Q4_K_M",
            "max_tokens": 80,
            "temperature": 1.0,
            "messages": [ { "role": "user", "content": "Tell me about a European city." } ],
            "response_format": { "type": "json_schema", "json_schema": { "name": "city", "strict": true, "schema": schema } }
        })
    };
    for _ in 0..3 {
        let (st, b) = call(&app, "POST", "/v1/chat/completions", Some(body(schema.clone()))).await;
        assert_eq!(st, StatusCode::OK, "{b}");
        let j: Value = serde_json::from_str(&b).unwrap();
        let content = j["choices"][0]["message"]["content"].as_str().unwrap();
        let doc: Value = serde_json::from_str(content).unwrap_or_else(|e| panic!("not JSON ({e}): {content:?}"));
        assert!(["Paris", "Rome", "Oslo"].contains(&doc["city"].as_str().unwrap()), "{content}");
        assert!(doc["population_millions"].is_number(), "{content}");
        assert!(doc["capital"].is_boolean(), "{content}");
        assert_eq!(doc.as_object().unwrap().len(), 3, "{content}");
    }
    let (st, b) = call(
        &app,
        "POST",
        "/v1/chat/completions",
        Some(body(json!({ "allOf": [ { "type": "string" } ] }))),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{b}");
    assert!(b.contains("allOf"), "{b}");
}

/// `logprobs` / `top_logprobs`: one entry per generated token, sorted alternatives, and the chosen
/// token of a greedy run is the most likely one. Skips without the model.
#[tokio::test]
async fn openai_logprobs() {
    let _gpu = GPU_TEST_LOCK.lock().await;
    let home = std::env::var("HOME").unwrap_or_default();
    let model_path = PathBuf::from(&home).join("models/minicpm5-2b-abliterated-Q4_K_M.gguf");
    if !model_path.exists() {
        return;
    }
    let mut cfg = ServerConfig::default();
    cfg.models_dirs.push(model_path.parent().unwrap().to_path_buf());
    let app = build_router(AppState::new(cfg));
    let body = |extra: Value| {
        let mut b = json!({ "model": "minicpm5-2b-abliterated-Q4_K_M", "max_tokens": 6, "temperature": 0.0,
            "messages": [ { "role": "user", "content": "Say hello." } ] });
        for (k, v) in extra.as_object().unwrap() {
            b[k] = v.clone();
        }
        b
    };
    let (st, b) = call(
        &app,
        "POST",
        "/v1/chat/completions",
        Some(body(json!({ "logprobs": true, "top_logprobs": 3 }))),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{b}");
    let j: Value = serde_json::from_str(&b).unwrap();
    let content = j["choices"][0]["logprobs"]["content"].as_array().unwrap();
    assert_eq!(content.len() as u64, j["usage"]["completion_tokens"].as_u64().unwrap());
    for t in content {
        let lp = t["logprob"].as_f64().unwrap();
        assert!(lp <= 1e-6, "{t}");
        let top = t["top_logprobs"].as_array().unwrap();
        assert_eq!(top.len(), 3);
        let vals: Vec<f64> = top.iter().map(|x| x["logprob"].as_f64().unwrap()).collect();
        assert!(vals.windows(2).all(|w| w[0] >= w[1]), "top_logprobs sorted: {vals:?}");
        assert!((lp - vals[0]).abs() < 1e-4, "greedy picks the most likely token: {t}");
    }
    // Greedy output is the same with and without logprobs (speculation is off for the former only).
    let (_, plain) = call(&app, "POST", "/v1/chat/completions", Some(body(json!({})))).await;
    let jp: Value = serde_json::from_str(&plain).unwrap();
    assert_eq!(jp["choices"][0]["message"]["content"], j["choices"][0]["message"]["content"]);
    // Streaming carries the same log-probabilities, in chunks with `logprobs.content`.
    let (st, sse) = call(
        &app,
        "POST",
        "/v1/chat/completions",
        Some(body(json!({ "logprobs": true, "top_logprobs": 3, "stream": true }))),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{sse}");
    let mut streamed = Vec::new();
    for line in sse.lines().filter_map(|l| l.strip_prefix("data: ")) {
        if line == "[DONE]" {
            continue;
        }
        let v: Value = serde_json::from_str(line).unwrap();
        if let Some(c) = v["choices"][0]["logprobs"]["content"].as_array() {
            streamed.extend(c.iter().cloned());
        }
    }
    assert_eq!(&streamed, content, "streamed log-probabilities match the non-streaming ones");
}

/// Image input through the OpenAI and Anthropic APIs (CPU Qwen3-VL path). Skips without the model files.
#[tokio::test]
async fn chat_with_images_native_qwen3vl() {
    image_chat_roundtrip(BackendKind::Vulkan).await;
}

/// Same through the HIP decoder (the vision encoder stays on Vulkan). Skips without a ROCm GPU.
#[tokio::test]
async fn chat_with_images_native_qwen3vl_hip() {
    if !ocak_federation::hip_probe().available {
        return;
    }
    image_chat_roundtrip(BackendKind::Hip).await;
}

async fn image_chat_roundtrip(backend: BackendKind) {
    let _gpu = GPU_TEST_LOCK.lock().await;
    use base64::Engine as _;
    let home = std::env::var("HOME").unwrap_or_default();
    let dir = PathBuf::from(&home).join("models/qwen3-vl-2b");
    if !dir.join("Qwen3VL-2B-Instruct-Q4_K_M.gguf").exists() || !dir.join("mmproj-Qwen3VL-2B-Instruct-F16.gguf").exists() {
        return;
    }
    let app = build_router(AppState::new(ServerConfig {
        models_dirs: vec![dir],
        native_vision: true,
        backend,
        ..Default::default()
    }));
    // Light background, red disc in the middle, blue square lower left.
    let img = image::RgbImage::from_fn(224, 224, |x, y| {
        let (dx, dy) = (x as i32 - 112, y as i32 - 112);
        if dx * dx + dy * dy < 70 * 70 {
            image::Rgb([220, 30, 30])
        } else if (20..70).contains(&x) && (150..200).contains(&y) {
            image::Rgb([20, 60, 200])
        } else {
            image::Rgb([240, 240, 240])
        }
    });
    let mut png = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png).unwrap();
    let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
    let q = "Which colors are the circle and the square? Answer in one short sentence.";
    let body = |stream: bool| {
        json!({ "model": "Qwen3VL-2B-Instruct-Q4_K_M", "max_tokens": 32, "temperature": 0.0, "stream": stream,
            "messages": [ { "role": "user", "content": [
                { "type": "image_url", "image_url": { "url": format!("data:image/png;base64,{b64}") } },
                { "type": "text", "text": q } ] } ] })
    };
    let (st, b) = call(&app, "POST", "/v1/chat/completions", Some(body(false))).await;
    assert_eq!(st, StatusCode::OK, "{b}");
    let j: Value = serde_json::from_str(&b).unwrap();
    let text = j["choices"][0]["message"]["content"].as_str().unwrap().to_lowercase();
    assert!(text.contains("red") && text.contains("blue"), "answer: {text}");
    assert!(j["usage"]["prompt_tokens"].as_u64().unwrap() > 60, "image tokens are counted: {b}");

    // The same request again reuses the cached KV pages of the prompt and answers identically.
    let (st, b2) = call(&app, "POST", "/v1/chat/completions", Some(body(false))).await;
    assert_eq!(st, StatusCode::OK, "{b2}");
    let j2: Value = serde_json::from_str(&b2).unwrap();
    assert_eq!(j2["choices"][0]["message"]["content"].as_str().unwrap().to_lowercase(), text);
    // A different picture under the same text must not hit the first picture's cache entries.
    let other = image::RgbImage::from_fn(224, 224, |x, y| {
        let (dx, dy) = (x as i32 - 112, y as i32 - 112);
        if dx * dx + dy * dy < 70 * 70 {
            image::Rgb([20, 170, 40])
        } else if (20..70).contains(&x) && (150..200).contains(&y) {
            image::Rgb([220, 30, 30])
        } else {
            image::Rgb([240, 240, 240])
        }
    });
    let mut png2 = Vec::new();
    other
        .write_to(&mut std::io::Cursor::new(&mut png2), image::ImageFormat::Png)
        .unwrap();
    let mut b_other = body(false);
    b_other["messages"][0]["content"][0]["image_url"]["url"] = json!(format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(&png2)
    ));
    let (st, b3) = call(&app, "POST", "/v1/chat/completions", Some(b_other)).await;
    assert_eq!(st, StatusCode::OK, "{b3}");
    let j3: Value = serde_json::from_str(&b3).unwrap();
    let t3 = j3["choices"][0]["message"]["content"].as_str().unwrap().to_lowercase();
    assert!(t3.contains("green") && !t3.contains("blue"), "second picture answer: {t3}");

    // Streaming gives the same text.
    let (st, sse) = call(&app, "POST", "/v1/chat/completions", Some(body(true))).await;
    assert_eq!(st, StatusCode::OK);
    let mut streamed = String::new();
    for line in sse.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|l| *l != "[DONE]") {
        let v: Value = serde_json::from_str(line).unwrap();
        if let Some(c) = v["choices"][0]["delta"]["content"].as_str() {
            streamed.push_str(c);
        }
    }
    assert_eq!(streamed.to_lowercase(), text);

    // Anthropic Messages API with a base64 image source.
    let (st, b) = call(
        &app,
        "POST",
        "/v1/messages",
        Some(json!({ "model": "Qwen3VL-2B-Instruct-Q4_K_M", "max_tokens": 32, "temperature": 0.0,
            "messages": [ { "role": "user", "content": [
                { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": b64 } },
                { "type": "text", "text": q } ] } ] })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{b}");
    let j: Value = serde_json::from_str(&b).unwrap();
    let a = j["content"][0]["text"].as_str().unwrap().to_lowercase();
    assert!(a.contains("red") && a.contains("blue"), "anthropic answer: {a}");

    // Client mistakes are 400s, not crashes.
    let mut bad = body(false);
    bad["messages"][0]["content"][0]["image_url"]["url"] = json!("https://example.com/x.png");
    let (st, b) = call(&app, "POST", "/v1/chat/completions", Some(bad)).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{b}");
    // Marker text typed by the client is fenced text, not an image marker: the one real image still matches its one
    // placeholder, so the request is answered (it used to be refused as a marker-count mismatch).
    let mut literal = body(false);
    literal["messages"][0]["content"][1]["text"] = json!("<|image_pad|> what is this");
    let (st, b) = call(&app, "POST", "/v1/chat/completions", Some(literal)).await;
    assert_eq!(st, StatusCode::OK, "{b}");
}

fn catalog_entry(id: &str, path: std::path::PathBuf) -> ocak_gguf::catalog::CatalogEntry {
    ocak_gguf::catalog::CatalogEntry {
        id: id.to_string(),
        path,
        size_bytes: 0,
        arch: "gemma3".into(),
        quant_summary: String::new(),
        n_layers: 0,
        n_ctx_train: 0,
        sha256: None,
        is_mmproj: false,
    }
}

#[test]
fn draft_choice_resolution_from_presets() {
    use ocak_engine::DraftChoice;
    let dir = std::env::temp_dir().join(format!("ocak-draft-choice-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let big = dir.join("big-27b.gguf");
    let small = dir.join("small-1b.gguf");
    std::fs::write(&big, b"x").unwrap();
    std::fs::write(&small, b"x").unwrap();
    let target = catalog_entry("big-27b", big.clone());
    let catalog = vec![target.clone(), catalog_entry("small-1b", small.clone())];
    let dirs = vec![dir.clone()];
    let resolve = |v: Option<&str>, t: Option<&str>| crate::state::resolve_draft_choice(v, t, &target, &catalog, &dirs);
    // Key absent: the environment decides.
    assert!(matches!(resolve(None, None), DraftChoice::FromEnv));
    // Explicitly off, any case.
    assert!(matches!(resolve(Some("none"), None), DraftChoice::Off));
    assert!(matches!(resolve(Some("OFF"), None), DraftChoice::Off));
    assert!(matches!(resolve(Some(""), None), DraftChoice::Off));
    // By catalog id (with or without .gguf, any case), by absolute path, by file name in the models dir.
    for v in ["small-1b", "small-1b.gguf", "SMALL-1B"] {
        match resolve(Some(v), Some("4")) {
            DraftChoice::Model { path, tokens } => {
                assert_eq!(path, small, "{v}");
                assert_eq!(tokens, Some(4));
            }
            other => panic!("{v}: {other:?}"),
        }
    }
    match resolve(Some(small.to_str().unwrap()), Some("not a number")) {
        DraftChoice::Model { path, tokens } => {
            assert_eq!(path, small);
            assert_eq!(tokens, None, "an unparsable draft-tokens falls back to the default");
        }
        other => panic!("{other:?}"),
    }
    // A draft that is missing, or the model itself, is switched off.
    assert!(matches!(resolve(Some("no-such-model"), None), DraftChoice::Off));
    assert!(matches!(resolve(Some("big-27b"), None), DraftChoice::Off));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Gemma 4's own template renders our tool declarations, calls and results (skipped without the model).
#[test]
fn gemma4_template_renders_native_tool_turns() {
    let path = std::path::PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("models/gemma-4-12b-it-Q4_K_M.gguf");
    if !path.exists() {
        eprintln!("skipping: {} not found", path.display());
        return;
    }
    let g = ocak_gguf::GgufFile::open(&path).unwrap();
    let tok = ocak_tok::Tokenizer::from_gguf(&g).unwrap();
    let (fam, jinja) = crate::state::resolve_for(&tok);
    let tools = crate::tools::extract_openai_tools(&[json!({"type": "function", "function": {
        "name": "bash", "description": "Run a command",
        "parameters": {"type": "object", "required": ["command"], "properties": {
            "command": {"type": "string", "description": "What to run"}, "timeout": {"type": "number"}}}}})]);
    let dialect = crate::tools::ToolDialect::Gemma4;
    let msgs = crate::tools::openai_to_chat(
        &[
            json!({"role": "user", "content": "list files"}),
            json!({"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
                "function": {"name": "bash", "arguments": "{\"command\":\"ls -la\",\"timeout\":5}"}}]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "a.py"}),
        ],
        &tools,
        dialect,
    );
    let prompt = ocak_tok::template::render_resolved(fam, jinja.as_deref(), &msgs, true, false);
    // Strip the literal-text fences: the checks are about the template's own layout.
    let prompt = prompt.replace(['\u{E000}', '\u{E001}'], "");
    for want in [
        "<|tool>declaration:bash{description:<|\"|>Run a command<|\"|>,parameters:{properties:{command:{description:<|\"|>What to run<|\"|>,type:<|\"|>STRING<|\"|>},timeout:{type:<|\"|>NUMBER<|\"|>}},required:[<|\"|>command<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|>",
        "<|tool_call>call:bash{command:<|\"|>ls -la<|\"|>,timeout:5}<tool_call|>",
        "<|tool_response>response:bash{value:<|\"|>a.py<|\"|>}<tool_response|>",
    ] {
        assert!(prompt.contains(want), "missing {want:?} in:\n{prompt}");
    }
    // The turn is left open after the tool result so the model continues it.
    assert!(!prompt.trim_end().ends_with("<turn|>"), "{prompt}");
}

fn tiny_gguf(path: &std::path::Path) {
    let mut b = b"GGUF".to_vec();
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes()); // tensors
    b.extend_from_slice(&1u64.to_le_bytes()); // kv
    b.extend_from_slice(&20u64.to_le_bytes());
    b.extend_from_slice(b"general.architecture");
    b.extend_from_slice(&8u32.to_le_bytes());
    b.extend_from_slice(&5u64.to_le_bytes());
    b.extend_from_slice(b"llama");
    std::fs::write(path, b).unwrap();
}

#[tokio::test]
async fn delete_model_removes_only_the_exact_file() {
    let dir = std::env::temp_dir().join(format!("ocak-delete-model-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("solo")).unwrap();
    tiny_gguf(&dir.join("alpha-7b.gguf"));
    tiny_gguf(&dir.join("solo").join("beta.gguf"));
    std::fs::write(dir.join("notes.txt"), "keep").unwrap();
    let cfg = ServerConfig {
        models_dirs: vec![dir.clone()],
        ..Default::default()
    };
    let app = build_router(AppState::new(cfg));
    // A prefix or substring is not an id.
    let (st, _) = call(&app, "DELETE", "/v1/ocak/models/alpha", None).await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    assert!(dir.join("alpha-7b.gguf").exists());
    let (st, body) = call(&app, "DELETE", "/v1/ocak/models/alpha-7b", None).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    assert!(!dir.join("alpha-7b.gguf").exists());
    assert!(dir.join("notes.txt").exists());
    let (st, _) = call(&app, "DELETE", "/v1/ocak/models/alpha-7b", None).await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    // A model alone in a subfolder takes the folder along; the models directory stays.
    let (st, _) = call(&app, "DELETE", "/v1/ocak/models/beta.gguf", None).await;
    assert_eq!(st, StatusCode::OK);
    assert!(!dir.join("solo").exists() && dir.exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn document_estimate_counts_without_loading_the_model() {
    use base64::Engine as _;
    let dir = std::env::temp_dir().join(format!("ocak-doc-estimate-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    tiny_gguf(&dir.join("tiny.gguf")); // no vocabulary: the estimate falls back to chars / 4
    let cfg = ServerConfig {
        models_dirs: vec![dir.clone()],
        max_ctx: 4096,
        ..Default::default()
    };
    let app = build_router(AppState::new(cfg));
    let data = format!(
        "data:text/plain;base64,{}",
        base64::engine::general_purpose::STANDARD.encode("x".repeat(400))
    );
    let (st, body) = call(
        &app,
        "POST",
        "/v1/ocak/documents/estimate",
        Some(json!({ "model": "tiny", "filename": "a.txt", "file_data": data })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    // The extracted text carries a short filename header on top of the 400 characters.
    let chars = v["chars"].as_u64().unwrap();
    assert!((400..460).contains(&chars), "{chars}");
    assert_eq!((v["tokens"].as_u64(), v["context"].as_u64()), (Some(chars / 4), Some(4096)));
    assert_eq!((v["exact"].as_bool(), v["context_is_loaded"].as_bool()), (Some(false), Some(false)));
    let (st, _) = call(
        &app,
        "POST",
        "/v1/ocak/documents/estimate",
        Some(json!({ "model": "nope", "filename": "a.txt", "file_data": data })),
    )
    .await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    let (st, _) = call(
        &app,
        "POST",
        "/v1/ocak/documents/estimate",
        Some(json!({ "model": "tiny", "filename": "a.txt", "file_data": "data:text/plain;base64,@@@" })),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn named_tool_choice_must_reference_a_declared_tool() {
    let dir = std::env::temp_dir().join(format!("ocak-tool-choice-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    tiny_gguf(&dir.join("tiny.gguf"));
    let app = build_router(AppState::new(ServerConfig {
        models_dirs: vec![dir.clone()],
        ..Default::default()
    }));

    let openai = json!({
        "model": "tiny",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {"name": "known"}}],
        "tool_choice": {"type": "function", "function": {"name": "missing"}}
    });
    let (st, body) = call(&app, "POST", "/v1/chat/completions", Some(openai)).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["error"]["type"], "invalid_request_error");
    assert!(v["error"]["message"].as_str().unwrap().contains("missing"), "{body}");

    let anthropic = json!({
        "model": "tiny",
        "max_tokens": 1,
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"name": "known", "input_schema": {"type": "object"}}],
        "tool_choice": {"type": "tool", "name": "missing"}
    });
    let (st, body) = call(&app, "POST", "/v1/messages", Some(anthropic.clone())).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["error"]["type"], "invalid_request_error");
    assert!(v["error"]["message"].as_str().unwrap().contains("missing"), "{body}");

    let (st, body) = call(&app, "POST", "/v1/messages/count_tokens", Some(anthropic)).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["error"]["type"], "invalid_request_error");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn attachments_round_trip_by_content_hash() {
    let dir = std::env::temp_dir().join(format!("ocak-att-http-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let cfg = ServerConfig {
        models_dirs: vec![dir.clone()],
        ..Default::default()
    };
    let app = build_router(AppState::new(cfg));
    let send = |method: &str, uri: String, body: &'static str| {
        let req = Request::builder()
            .method(method)
            .uri(uri)
            .header("host", "127.0.0.1")
            .body(Body::from(body))
            .unwrap();
        let app = app.clone();
        async move {
            let resp = app.oneshot(req).await.unwrap();
            let st = resp.status();
            (
                st,
                String::from_utf8_lossy(&resp.into_body().collect().await.unwrap().to_bytes()).into_owned(),
            )
        }
    };
    let (st, body) = send("PUT", "/v1/ocak/attachments".into(), "data:text/plain;base64,aGk=").await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let id = v["id"].as_str().unwrap().to_string();
    assert_eq!(id.len(), 64);
    // The same content is the same attachment.
    let (_, again) = send("PUT", "/v1/ocak/attachments".into(), "data:text/plain;base64,aGk=").await;
    assert_eq!(serde_json::from_str::<Value>(&again).unwrap()["id"], id.as_str());
    let (st, got) = send("GET", format!("/v1/ocak/attachments/{id}"), "").await;
    assert_eq!((st, got.as_str()), (StatusCode::OK, "data:text/plain;base64,aGk="));
    assert_eq!(send("PUT", "/v1/ocak/attachments".into(), "").await.0, StatusCode::BAD_REQUEST);
    // Only hex ids reach the file system.
    assert_eq!(
        send("GET", "/v1/ocak/attachments/..%2F..%2Fetc%2Fpasswd".into(), "").await.0,
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        send("GET", format!("/v1/ocak/attachments/{}", "0".repeat(64)), "").await.0,
        StatusCode::NOT_FOUND
    );
    assert_eq!(send("DELETE", format!("/v1/ocak/attachments/{id}"), "").await.0, StatusCode::OK);
    assert_eq!(send("GET", format!("/v1/ocak/attachments/{id}"), "").await.0, StatusCode::NOT_FOUND);
    let _ = std::fs::remove_dir_all(&dir);
}

/// One part of a split model: part `no` (1-based) of `count`, with architecture metadata only in the first.
fn tiny_split_part(path: &std::path::Path, no: u16, count: u16) {
    let mut b = b"GGUF".to_vec();
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes()); // tensors
    let kvs = if no == 1 { 3u64 } else { 2 };
    b.extend_from_slice(&kvs.to_le_bytes());
    let key = |b: &mut Vec<u8>, k: &str, ty: u32| {
        b.extend_from_slice(&(k.len() as u64).to_le_bytes());
        b.extend_from_slice(k.as_bytes());
        b.extend_from_slice(&ty.to_le_bytes());
    };
    if no == 1 {
        key(&mut b, "general.architecture", 8);
        b.extend_from_slice(&5u64.to_le_bytes());
        b.extend_from_slice(b"llama");
    }
    key(&mut b, "split.no", 2);
    b.extend_from_slice(&(no - 1).to_le_bytes());
    key(&mut b, "split.count", 2);
    b.extend_from_slice(&count.to_le_bytes());
    std::fs::write(path, b).unwrap();
}

#[tokio::test]
async fn a_split_model_is_one_catalog_entry_and_is_deleted_whole() {
    let dir = std::env::temp_dir().join(format!("ocak-split-model-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let part = |n: u16| dir.join(format!("big-Q4-{n:05}-of-00003.gguf"));
    for n in 1..=3 {
        tiny_split_part(&part(n), n, 3);
    }
    tiny_gguf(&dir.join("other.gguf"));
    let cfg = ServerConfig {
        models_dirs: vec![dir.clone()],
        ..Default::default()
    };
    let state = AppState::new(cfg);
    let ids: Vec<String> = state.catalog().iter().map(|e| e.id.clone()).collect();
    assert_eq!(ids, ["big-Q4", "other"], "{ids:?}");
    let entry = state.find_model("big-Q4").unwrap();
    assert_eq!(
        entry.size_bytes,
        (1..=3).map(|n| std::fs::metadata(part(n)).unwrap().len()).sum::<u64>()
    );
    let app = build_router(state);
    let (st, _) = call(&app, "DELETE", "/v1/ocak/models/big-Q4", None).await;
    assert_eq!(st, StatusCode::OK);
    assert!((1..=3).all(|n| !part(n).exists()));
    assert!(dir.join("other.gguf").exists());
    // A model missing a part is not listed at all.
    for n in 1..=3 {
        tiny_split_part(&part(n), n, 3);
    }
    std::fs::remove_file(part(2)).unwrap();
    assert_eq!(
        AppState::new(ServerConfig {
            models_dirs: vec![dir.clone()],
            ..Default::default()
        })
        .catalog()
        .len(),
        1
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A request renders its prompt with the chat template of the model it asked for, whichever model is resident (an
/// earlier version read one global "active template", so a request racing a model swap was rendered with the wrong
/// model's markers: Gemma 4 image requests came back empty).
#[tokio::test]
async fn prompts_render_with_the_template_of_the_requested_model() {
    use ocak_tok::template::JinjaTemplate;
    let state = AppState::new(ServerConfig::default());
    let tpl = |marker: &str| {
        let src = format!("{{% for m in messages %}}{marker}[{{{{ m['content'] }}}}]{{% endfor %}}");
        std::sync::Arc::new(JinjaTemplate::new(&src, "", "").unwrap())
    };
    {
        let mut t = state.templates.write().unwrap();
        t.insert(
            "model-a".into(),
            crate::state::ModelTemplate {
                jinja: Some(tpl("A")),
                opens_think: false,
                tool_dialect: None,
                max_ctx: 4096,
            },
        );
        t.insert(
            "model-b".into(),
            crate::state::ModelTemplate {
                jinja: Some(tpl("B")),
                opens_think: true,
                tool_dialect: None,
                max_ctx: 131072,
            },
        );
    }
    let msgs = [ocak_tok::ChatMessage::new("user", "hi")];
    let fam = ocak_tok::TemplateFamily::Jinja;
    // Interleaved, as concurrent requests for different models would be.
    for _ in 0..3 {
        // (User text is fenced with private-use markers in the rendered prompt.)
        let plain = |s: String| s.replace(['\u{e000}', '\u{e001}'], "");
        assert_eq!(plain(state.render_prompt("model-a", fam, &msgs, false)), "A[hi]");
        assert_eq!(plain(state.render_prompt("model-b", fam, &msgs, false)), "B[hi]");
    }
    assert!(!state.template_opens_think("model-a") && state.template_opens_think("model-b"));
    assert!(!state.template_opens_think("model-never-loaded"));
    // The context limit is per model too (the Anthropic route used the last-loaded model's).
    assert_eq!(
        (state.max_ctx_of("model-a"), state.max_ctx_of("model-b"), state.max_ctx_of("nope")),
        (4096, 131072, 0)
    );
}
