//! Hugging Face downloads for the web UI (see `crate::hf`). The network work runs on blocking threads.
use crate::*;
use axum::extract::{Path as AxPath, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::Value;
use std::sync::Arc;

#[derive(Deserialize)]
pub(crate) struct SearchQ {
    #[serde(default)]
    q: String,
    #[serde(default)]
    sort: String,
}

#[derive(Deserialize)]
pub(crate) struct FilesQ {
    repo: String,
}

#[derive(Deserialize)]
pub(crate) struct DownloadReq {
    repo: String,
    files: Vec<String>,
}

async fn blocking(f: impl FnOnce() -> Result<Value, String> + Send + 'static) -> Response {
    match tokio::task::spawn_blocking(f).await {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => oai_error(StatusCode::BAD_REQUEST, e),
        Err(e) => oai_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

pub(crate) async fn hf_search(Query(q): Query<SearchQ>) -> Response {
    if q.q.len() > 200 {
        return oai_error(StatusCode::BAD_REQUEST, "search text too long");
    }
    blocking(move || crate::hf::search(&q.q, &q.sort)).await
}

pub(crate) async fn hf_files(State(st): State<Arc<AppState>>, Query(q): Query<FilesQ>) -> Response {
    blocking(move || crate::hf::files(&st, &q.repo)).await
}

#[derive(Deserialize)]
pub(crate) struct FitQ {
    repo: String,
    ctx: Option<usize>,
}

pub(crate) async fn hf_fit(State(st): State<Arc<AppState>>, Query(q): Query<FitQ>) -> Response {
    let ctx = q.ctx.unwrap_or(st.cfg.max_ctx).clamp(256, 1 << 24);
    blocking(move || {
        let free = st.free_mem_for_load();
        crate::hf::fit(&st, &q.repo, ctx, free)
    })
    .await
}

pub(crate) async fn starter_picks(State(st): State<Arc<AppState>>) -> Response {
    blocking(move || crate::starter::starter(&st)).await
}

pub(crate) async fn hf_download(State(st): State<Arc<AppState>>, Json(req): Json<DownloadReq>) -> Response {
    blocking(move || crate::hf::start(&st, &req.repo, &req.files)).await
}

pub(crate) async fn hf_downloads(State(st): State<Arc<AppState>>) -> Response {
    Json(crate::hf::list(&st)).into_response()
}

pub(crate) async fn hf_cancel(State(st): State<Arc<AppState>>, AxPath(id): AxPath<u64>) -> Response {
    if crate::hf::cancel(&st, id) {
        Json(serde_json::json!({ "cancelled": id })).into_response()
    } else {
        oai_error(StatusCode::NOT_FOUND, "no such download")
    }
}

pub(crate) async fn hf_resume(State(st): State<Arc<AppState>>, AxPath(id): AxPath<u64>) -> Response {
    let st2 = Arc::clone(&st);
    blocking(move || crate::hf::resume(&st2, id)).await
}

pub(crate) async fn hf_clear(State(st): State<Arc<AppState>>) -> Response {
    crate::hf::clear(&st);
    Json(serde_json::json!({ "cleared": true })).into_response()
}
