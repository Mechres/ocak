//! Web UI, health, status / events, model load / sleep, metrics and model list.
use crate::*;
use axum::extract::{Path as AxPath, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Response};
use axum::Json;
use ocak_gguf::catalog::CatalogEntry;
use ocak_sysfs::ModelResidencyState;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

pub(crate) async fn ui_page(State(st): State<Arc<AppState>>) -> Response {
    let mut r = Html(include_str!("../ui.html")).into_response();
    let h = r.headers_mut();
    h.insert(header::X_CONTENT_TYPE_OPTIONS, HeaderValue::from_static("nosniff"));
    // Another site must not show the page in a frame and lead clicks to its buttons. A server opened to other hosts may
    // be part of a dashboard on purpose.
    if !st.cfg.allow_remote_host {
        h.insert(header::CONTENT_SECURITY_POLICY, HeaderValue::from_static("frame-ancestors 'self'"));
        h.insert(header::X_FRAME_OPTIONS, HeaderValue::from_static("SAMEORIGIN"));
    }
    r
}

pub(crate) async fn health(State(st): State<Arc<AppState>>) -> Json<Value> {
    let snap = st.status_snapshot().await;
    Json(json!({ "status": "ok", "gpu": snap.gpu, "hip": snap.hip }))
}

pub(crate) async fn ocak_status(State(st): State<Arc<AppState>>) -> Json<StatusSnapshot> {
    Json(st.status_snapshot().await)
}

pub(crate) async fn ocak_events(State(st): State<Arc<AppState>>) -> Sse<impl futures::Stream<Item = Result<Event, Infallible>>> {
    let (tx, rx) = mpsc::channel(8);
    tokio::spawn(async move {
        let mut iv = tokio::time::interval(Duration::from_millis(500));
        loop {
            iv.tick().await;
            let snap = st.status_snapshot().await;
            let data = serde_json::to_string(&snap).unwrap_or_default();
            if tx.send(Ok(Event::default().data(data))).await.is_err() {
                break;
            }
        }
    });
    Sse::new(ReceiverStream::new(rx)).keep_alive(KeepAlive::default())
}

/// Loads a model of any kind with the engine that serves it.
async fn load_model(st: &Arc<AppState>, entry: &CatalogEntry) -> Result<(), String> {
    if entry.is_tts() {
        let (st, entry) = (Arc::clone(st), entry.clone());
        tokio::task::spawn_blocking(move || st.with_tts(&entry, |_| Ok(())))
            .await
            .unwrap_or_else(|e| Err(e.to_string()))
    } else if entry.is_encoder() {
        let (st, entry) = (Arc::clone(st), entry.clone());
        tokio::task::spawn_blocking(move || st.with_encoder(&entry, |_| Ok(())))
            .await
            .unwrap_or_else(|e| Err(e.to_string()))
    } else if entry.is_speech() {
        let mmproj = (!ocak_gguf::catalog::is_speech_arch(&entry.arch))
            .then(|| ocak_engine::audio::asr::find_mmproj(&entry.path))
            .flatten();
        st.ensure_asr(entry, mmproj.as_deref()).await
    } else if st.engine_kind(entry) == "native-vulkan" {
        st.ensure_native(entry).await.map(|_| ())
    } else {
        st.ensure_bridge(entry).await.map(|_| ())
    }
}

pub(crate) async fn ocak_load(State(st): State<Arc<AppState>>, AxPath(id): AxPath<String>) -> Response {
    let Some(entry) = st.find_model_exact(&id) else {
        return (StatusCode::NOT_FOUND, Json(json!({ "error": "model not found" }))).into_response();
    };
    match load_model(&st, &entry).await {
        Ok(()) => Json(json!({ "status": "loaded", "model": entry.id })).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": e }))).into_response(),
    }
}

pub(crate) async fn ocak_sleep(State(st): State<Arc<AppState>>, AxPath(id): AxPath<String>) -> Response {
    let Some(entry) = st.find_model_exact(&id) else {
        return (StatusCode::NOT_FOUND, Json(json!({ "error": format!("unknown model '{id}'") }))).into_response();
    };
    st.sleep_model(&entry.id).await;
    Json(json!({ "status": "warm_sleep", "model": entry.id })).into_response()
}

/// llama.cpp's name for a model's state.
fn router_status(residency: ModelResidencyState) -> &'static str {
    match residency {
        ModelResidencyState::Loading => "loading",
        ModelResidencyState::ActiveGpu | ModelResidencyState::CoResident => "loaded",
        ModelResidencyState::ColdCatalog | ModelResidencyState::WarmSleep => "unloaded",
    }
}

#[derive(serde::Deserialize)]
pub(crate) struct ModelName {
    #[serde(default)]
    model: String,
}

/// `POST /models/load` of llama.cpp's router. Answers when the model is loaded, or with the reason why it is not.
pub(crate) async fn models_load(State(st): State<Arc<AppState>>, Json(req): Json<ModelName>) -> Response {
    let Some(entry) = st.find_model_exact(&req.model) else {
        return oai_error(StatusCode::NOT_FOUND, "model is not found");
    };
    if router_status(st.governor.lock().await.state_of(&entry.id)) == "loaded" {
        return oai_error(StatusCode::BAD_REQUEST, "model is already running");
    }
    // In a task of its own: a client that hangs up must not leave a half-finished load behind.
    let res = tokio::spawn(async move { load_model(&st, &entry).await }).await;
    match res.unwrap_or_else(|e| Err(e.to_string())) {
        Ok(()) => Json(json!({ "success": true })).into_response(),
        Err(e) => oai_error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

/// `POST /models/unload` of llama.cpp's router. Waits for a running reply, and answers when the memory is free.
pub(crate) async fn models_unload(State(st): State<Arc<AppState>>, Json(req): Json<ModelName>) -> Response {
    let Some(entry) = st.find_model_exact(&req.model) else {
        return oai_error(StatusCode::BAD_REQUEST, "model is not found");
    };
    if router_status(st.governor.lock().await.state_of(&entry.id)) == "unloaded" {
        return oai_error(StatusCode::BAD_REQUEST, "model is not running");
    }
    match tokio::spawn(async move { st.sleep_model(&entry.id).await }).await {
        Ok(()) => Json(json!({ "success": true })).into_response(),
        Err(e) => oai_error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

#[derive(serde::Deserialize)]
pub(crate) struct SettingsUpdate {
    sleep_idle_seconds: Option<u64>,
    gpu: Option<String>,
}

/// Updates runtime server settings (`POST /v1/ocak/settings`), such as `sleep_idle_seconds` and `gpu`.
pub(crate) async fn ocak_settings(State(st): State<Arc<AppState>>, Json(req): Json<SettingsUpdate>) -> Response {
    if let Some(secs) = req.sleep_idle_seconds {
        let clamped = secs.min(86_400);
        st.set_sleep_idle_seconds(clamped).await;
        tracing::info!(sleep_idle_seconds = clamped, "updated runtime idle-sleep timeout");
    }
    let mut unloaded = false;
    if let Some(gpu_sel) = req.gpu {
        match st.set_gpu(Some(gpu_sel)).await {
            Ok(u) => {
                unloaded = u;
                tracing::info!(gpu = ?ocak_engine::preferred_gpu(), unloaded, "updated runtime GPU selection");
            }
            Err(e) => {
                return (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response();
            }
        }
    }
    let cur = st.governor.lock().await.cfg.sleep_idle_seconds;
    let (selected_gpu, gpu_devices) = st.gpu_devices_status();
    Json(json!({
        "sleep_idle_seconds": cur,
        "selected_gpu": selected_gpu,
        "gpu_devices": gpu_devices,
        "unloaded": unloaded,
    }))
    .into_response()
}

/// Deletes a model file from disk (`DELETE /v1/ocak/models/{id}`). The id must match exactly (no substring
/// lookup, which could pick another file), the model is unloaded first, and only `.gguf` files inside a
/// configured models directory are removed. Projectors and MTP heads are separate files and stay.
pub(crate) async fn ocak_delete(State(st): State<Arc<AppState>>, AxPath(id): AxPath<String>) -> Response {
    let err = |code: StatusCode, msg: String| (code, Json(json!({ "error": { "message": msg } }))).into_response();
    let clean = id.trim_end_matches(".gguf");
    let Some(entry) = st.catalog().iter().find(|e| e.id == clean).cloned() else {
        return err(StatusCode::NOT_FOUND, format!("unknown model '{id}'"));
    };
    // A split model is deleted whole, part by part.
    let files = ocak_gguf::model_files(&entry.path);
    let inside = files.iter().all(|f| {
        f.extension().is_some_and(|x| x.eq_ignore_ascii_case("gguf"))
            && std::fs::canonicalize(f.parent().unwrap_or(f)).is_ok_and(|parent| {
                st.cfg
                    .models_dirs
                    .iter()
                    .filter_map(|d| std::fs::canonicalize(d).ok())
                    .any(|d| parent.starts_with(d))
            })
    });
    if !inside {
        return err(StatusCode::FORBIDDEN, "the file is outside the models directories".into());
    }
    // Hold the load lock from the unload to the end: a request that reloads the model in between would map files
    // that are about to be unlinked.
    let _load_guard = st.load_lock.lock().await;
    st.sleep_model_locked(&entry.id).await;
    let parts = files.len();
    // A model that sat alone in its own subfolder takes the folder with it (never a models directory itself,
    // never a folder that still holds files: remove_dir fails on those).
    let real = |p: &std::path::Path| std::fs::canonicalize(p).ok();
    let folder = entry.path.parent().and_then(real);
    let folder = folder.filter(|p| !st.cfg.models_dirs.iter().any(|d| real(d).as_ref() == Some(p)));
    // Freeing the blocks of a file of many GB can take a while: not on an async worker.
    let removed = tokio::task::spawn_blocking(move || {
        // A symlink is removed itself, never its target. A part already gone does not stop the others going.
        let mut failed = None;
        for f in &files {
            match std::fs::remove_file(f) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    failed = Some(format!("could not delete {}: {e}", f.display()));
                    break;
                }
            }
        }
        if let Some(d) = folder {
            let _ = std::fs::remove_dir(d);
        }
        failed
    })
    .await;
    let failed = removed.unwrap_or_else(|e| Some(format!("could not delete the model: {e}")));
    st.rescan();
    match failed {
        None => {
            tracing::info!(model = %entry.id, path = %entry.path.display(), parts, "model deleted");
            Json(json!({ "status": "deleted", "model": entry.id, "freed_bytes": entry.size_bytes })).into_response()
        }
        Some(msg) => err(StatusCode::INTERNAL_SERVER_ERROR, msg),
    }
}

/// `POST /v1/ocak/documents/estimate` `{ model, filename, file_data }`: extracts the document the way a chat request
/// would and counts its tokens with the model's tokenizer, so the web UI can warn before a send that cannot fit.
/// `context` is the loaded model's served context, or for a model on disk the configured limit capped by its training
/// context (the real one is clamped to the free VRAM when it loads).
pub(crate) async fn ocak_doc_estimate(State(st): State<Arc<AppState>>, Json(req): Json<Value>) -> Response {
    let err = |code: StatusCode, msg: String| (code, Json(json!({ "error": { "message": msg } }))).into_response();
    let Some(entry) = req.get("model").and_then(|m| m.as_str()).and_then(|m| st.find_model(m)) else {
        return err(StatusCode::NOT_FOUND, "unknown model".into());
    };
    let mut messages = vec![json!({ "role": "user", "content": [ {
        "type": "file",
        "file": { "filename": req.get("filename").cloned().unwrap_or(json!("document")), "file_data": req.get("file_data").cloned().unwrap_or(Value::Null) }
    } ] })];
    let scan_pages = crate::documents::scan_pages(&st, &entry.id);
    if let Err(e) = crate::documents::expand_documents_async(&mut messages, scan_pages).await {
        return err(StatusCode::BAD_REQUEST, e);
    }
    // A scanned PDF becomes text markers and page images: `tokens` is the text, the images cost at most
    // `vision_max_tokens` each (`image_tokens`, an upper bound: the UI warns about it but does not block on it).
    let parts = messages[0]["content"].as_array().cloned().unwrap_or_default();
    let images = parts.iter().filter(|p| crate::vision::is_image_part(p)).count();
    let text: String = parts.iter().filter_map(|p| p["text"].as_str()).collect::<Vec<_>>().join("\n");
    let chars = text.chars().count();
    let tokens = cached_token_count(entry.path.clone(), text, false).await;
    let active = st.active_max_ctx.load(std::sync::atomic::Ordering::Relaxed) as usize;
    let loaded = active > 0 && st.status_snapshot().await.active.is_some_and(|a| a.id == entry.id);
    let context = if loaded {
        active
    } else {
        let requested = st.requested_ctx(&entry.id, entry.n_ctx_train);
        match entry.n_ctx_train as usize {
            0 => requested,
            t => t.min(requested),
        }
    };
    Json(json!({
        "chars": chars,
        "tokens": tokens.unwrap_or(chars / 4),
        "images": images,
        "image_tokens": images * st.cfg.vision_max_tokens,
        "exact": tokens.is_some() && images == 0,
        "context": context,
        "context_is_loaded": loaded,
    }))
    .into_response()
}

pub(crate) async fn metrics(State(st): State<Arc<AppState>>) -> String {
    let snap = st.status_snapshot().await;
    let mut s = String::new();
    if let Some(g) = snap.gpu {
        s.push_str(&format!("ocak_gpu_vram_used_bytes {}\n", g.vram_used_bytes));
        s.push_str(&format!("ocak_gpu_vram_total_bytes {}\n", g.vram_total_bytes));
        s.push_str(&format!("ocak_gpu_gtt_used_bytes {}\n", g.gtt_used_bytes));
        s.push_str(&format!("ocak_gpu_power_watts {:.3}\n", g.power_watts));
        s.push_str(&format!("ocak_gpu_temp_celsius {:.2}\n", g.temp_celsius));
        s.push_str(&format!("ocak_gpu_busy_percent {}\n", g.gpu_busy_percent));
    }
    s.push_str(&format!("ocak_tokens_generated_total {}\n", snap.tokens_generated_total));
    s.push_str(&format!("ocak_kv_radix_hits_total {}\n", snap.kv_radix_hits_total));
    s.push_str(&format!("ocak_prompt_tokens_total {}\n", snap.prompt_tokens_total));
    s.push_str(&format!("ocak_requests_total {}\n", snap.requests_total));
    s
}

pub(crate) async fn list_models(State(st): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({ "object": "list", "data": models_json(&st).await }))
}

/// One entry of the list, by id or alias.
pub(crate) async fn get_model(State(st): State<Arc<AppState>>, AxPath(name): AxPath<String>) -> Response {
    let Some(entry) = st.find_model(&name) else {
        return oai_error(StatusCode::NOT_FOUND, format!("unknown model {name}"));
    };
    match models_json(&st).await.into_iter().find(|m| m["id"] == entry.id.as_str()) {
        Some(m) => Json(m).into_response(),
        None => oai_error(StatusCode::NOT_FOUND, format!("unknown model {name}")),
    }
}

async fn models_json(st: &AppState) -> Vec<Value> {
    let snap = st.status_snapshot().await;
    // Only the resident model has a served context: it is clamped to the VRAM free when it loaded.
    let active = snap.active.as_ref().map(|a| (a.id.clone(), a.max_ctx));
    snap.models
        .into_iter()
        .filter(|m| !m.is_mmproj)
        .map(|m| {
            let served = active.as_ref().filter(|(id, _)| *id == m.id).map(|(_, c)| *c);
            json!({
                "id": m.id,
                "aliases": m.aliases,
                "object": "model",
                "owned_by": "ocak",
                "status": { "value": router_status(m.residency) },
                "ocak": {
                    "arch": m.arch,
                    "quant": m.quant,
                    "size_bytes": m.size_bytes,
                    "sha256": m.sha256,
                    "engine": m.engine,
                    "residency": m.residency,
                    "modalities": m.modalities,
                    "max_ctx": served,
                }
            })
        })
        .collect()
}
