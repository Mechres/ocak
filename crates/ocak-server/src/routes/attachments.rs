//! Chat attachments kept on the server for the web UI: the browser's storage is a few MB, a PDF or a recording is more.
//! Content-addressed (`PUT` returns the SHA-256 of the body, which is the id), stored as plain files next to the
//! models, oldest-used evicted past a size cap. The server never interprets them; the page stores a data URL.
use crate::*;
use axum::body::Bytes;
use axum::extract::{Path as AxPath, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Total size of the store; past it the least recently used attachments go.
const STORE_CAP_BYTES: u64 = 4 << 30;

/// Serializes stores (write + eviction): concurrent PUTs share the `.tmp` name of identical content, and one PUT's
/// eviction must not remove the file another has just stored.
static STORE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn store_dir(st: &AppState) -> Option<PathBuf> {
    st.cfg.models_dirs.first().map(|d| d.join(".ocak-attachments"))
}

fn valid_id(id: &str) -> bool {
    id.len() == 64 && id.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Removes the least recently used files (by modification time, which reads refresh) until the store fits `cap`;
/// `keep` is never removed.
fn evict(dir: &Path, cap: u64, keep: &str) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut files: Vec<(std::time::SystemTime, u64, PathBuf)> = rd
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let name = e.file_name();
            let name = name.to_string_lossy();
            if name.ends_with(".tmp") {
                // Stores are serialized, so this is what a crash or a failed write left behind.
                let _ = std::fs::remove_file(e.path());
                return None;
            }
            let m = valid_id(&name).then(|| e.metadata().ok())??;
            Some((m.modified().ok()?, m.len(), e.path()))
        })
        .collect();
    let mut total: u64 = files.iter().map(|f| f.1).sum();
    files.sort();
    for (_, len, path) in files {
        if total <= cap {
            break;
        }
        if path.file_name().is_some_and(|n| n == keep) {
            continue;
        }
        if std::fs::remove_file(&path).is_ok() {
            total -= len;
        }
    }
}

fn err(code: StatusCode, msg: &str) -> Response {
    (code, Json(json!({ "error": { "message": msg } }))).into_response()
}

pub(crate) async fn attachment_put(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let Some(dir) = store_dir(&st) else {
        return err(StatusCode::SERVICE_UNAVAILABLE, "no models directory configured");
    };
    if body.is_empty() {
        return err(StatusCode::BAD_REQUEST, "empty attachment");
    }
    let r = tokio::task::spawn_blocking(move || -> std::io::Result<(String, usize)> {
        let id = format!("{:x}", Sha256::digest(&body));
        let _store = STORE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        std::fs::create_dir_all(&dir)?;
        let path = dir.join(&id);
        if path.is_file() {
            // Already stored (the same file attached again): refresh its place in the LRU order.
            if let Ok(f) = std::fs::OpenOptions::new().write(true).open(&path) {
                let _ = f.set_modified(std::time::SystemTime::now());
            }
        } else {
            let tmp = dir.join(format!("{id}.tmp"));
            let stored = std::fs::write(&tmp, &body).and_then(|_| std::fs::rename(&tmp, &path));
            if let Err(e) = stored {
                let _ = std::fs::remove_file(&tmp);
                return Err(e);
            }
        }
        evict(&dir, STORE_CAP_BYTES, &id);
        Ok((id, body.len()))
    })
    .await;
    match r {
        Ok(Ok((id, size))) => Json(json!({ "id": id, "size": size })).into_response(),
        Ok(Err(e)) => err(StatusCode::INTERNAL_SERVER_ERROR, &format!("could not store the attachment: {e}")),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

pub(crate) async fn attachment_get(State(st): State<Arc<AppState>>, AxPath(id): AxPath<String>) -> Response {
    let (true, Some(dir)) = (valid_id(&id), store_dir(&st)) else {
        return err(StatusCode::NOT_FOUND, "no such attachment");
    };
    let path = dir.join(&id);
    let r = tokio::task::spawn_blocking(move || {
        let data = std::fs::read(&path).ok()?;
        if let Ok(f) = std::fs::OpenOptions::new().write(true).open(&path) {
            let _ = f.set_modified(std::time::SystemTime::now());
        }
        Some(data)
    })
    .await;
    match r {
        Ok(Some(data)) => (
            [
                (header::CONTENT_TYPE, "application/octet-stream"),
                (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
            ],
            data,
        )
            .into_response(),
        _ => err(StatusCode::NOT_FOUND, "no such attachment"),
    }
}

pub(crate) async fn attachment_delete(State(st): State<Arc<AppState>>, AxPath(id): AxPath<String>) -> Response {
    let (true, Some(dir)) = (valid_id(&id), store_dir(&st)) else {
        return err(StatusCode::NOT_FOUND, "no such attachment");
    };
    // Gone already is fine: the page deletes what its removed chats referenced.
    let path = dir.join(&id);
    let _ = tokio::task::spawn_blocking(move || std::fs::remove_file(path)).await;
    Json(json!({ "deleted": id })).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_and_eviction() {
        assert!(valid_id(&"ab12".repeat(16)));
        for bad in ["", "../x", &"AB12".repeat(16), &"ab12".repeat(17), &format!("{}/", "a".repeat(63))] {
            assert!(!valid_id(bad), "{bad}");
        }
        let dir = std::env::temp_dir().join(format!("ocak-att-evict-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let ids: Vec<String> = (0..4).map(|i| format!("{i}").repeat(64)).collect();
        for (i, id) in ids.iter().enumerate() {
            let p = dir.join(id);
            std::fs::write(&p, vec![0u8; 10]).unwrap();
            let f = std::fs::OpenOptions::new().write(true).open(&p).unwrap();
            f.set_modified(std::time::SystemTime::now() - std::time::Duration::from_secs(100 - i as u64 * 10))
                .unwrap();
        }
        std::fs::write(dir.join("left.tmp"), b"x").unwrap();
        // 40 bytes, cap 25: the two oldest go, but never the one named in `keep` (the oldest here).
        evict(&dir, 25, &ids[0]);
        let left: Vec<bool> = ids.iter().map(|i| dir.join(i).exists()).collect();
        assert_eq!(left, [true, false, false, true]);
        assert!(!dir.join("left.tmp").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
