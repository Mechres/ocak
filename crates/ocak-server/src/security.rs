//! Loopback Host / Origin checks and API-key authentication middleware.
use crate::*;
use axum::extract::{Request as AxRequest, State};
use axum::http::StatusCode;
use axum::middleware::Next;
use axum::response::Response;
use std::sync::Arc;

/// `host[:port]` naming the loopback interface, and nothing else (no userinfo, path or junk).
pub(crate) fn is_loopback_host(host: &str) -> bool {
    let h = host.trim();
    let port_ok = |p: &str| {
        p.is_empty()
            || p.strip_prefix(':')
                .is_some_and(|d| !d.is_empty() && d.len() <= 5 && d.bytes().all(|b| b.is_ascii_digit()))
    };
    if let Some(rest) = h.strip_prefix('[') {
        return rest.strip_prefix("::1]").is_some_and(port_ok);
    }
    let (bare, port) = h.find(':').map_or((h, ""), |i| (&h[..i], &h[i..]));
    matches!(bare.to_ascii_lowercase().as_str(), "localhost" | "127.0.0.1") && port_ok(port)
}

pub(crate) fn is_loopback_origin(origin: &str) -> bool {
    let s = origin.trim();
    let rest = s.strip_prefix("http://").or_else(|| s.strip_prefix("https://")).unwrap_or("");
    if rest.is_empty() {
        return false;
    }
    let host_port = rest.split('/').next().unwrap_or("");
    is_loopback_host(host_port)
}

/// Port of a `host[:port]` (or `[::1][:port]`), with `default` when none is written.
fn port_of(host_port: &str, default: u16) -> Option<u16> {
    let after_host = match host_port.strip_prefix('[') {
        Some(r) => r.split_once(']').map(|x| x.1)?,
        None => host_port.find(':').map_or("", |i| &host_port[i..]),
    };
    match after_host.strip_prefix(':') {
        Some(p) => p.parse().ok(),
        None if after_host.is_empty() => Some(default),
        None => None,
    }
}

/// A browser origin may only reach the server from a page the server itself serves: loopback and the same port as
/// the request's Host. A page on another local port (any dev server, any local app) could otherwise send simple
/// cross-origin POSTs, which need no preflight, to the model load / sleep endpoints.
pub(crate) fn origin_matches_host(origin: &str, host: &str) -> bool {
    let s = origin.trim();
    let (rest, default) = match (s.strip_prefix("http://"), s.strip_prefix("https://")) {
        (Some(r), _) => (r, 80),
        (_, Some(r)) => (r, 443),
        _ => return false,
    };
    let origin_hp = rest.split('/').next().unwrap_or("");
    is_loopback_origin(s) && port_of(origin_hp, default).is_some() && port_of(origin_hp, default) == port_of(host.trim(), 80)
}

pub(crate) fn ct_eq(a: &str, b: &str) -> bool {
    let (ab, bb) = (a.as_bytes(), b.as_bytes());
    if ab.len() != bb.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in ab.iter().zip(bb.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

pub(crate) async fn security_middleware(State(st): State<Arc<AppState>>, req: AxRequest, next: Next) -> Response {
    if !st.cfg.allow_remote_host {
        // Missing or non-UTF-8 Host header fails closed against DNS-rebinding / HTTP/1.0 bypasses.
        let host_ok = req
            .headers()
            .get("host")
            .and_then(|h| h.to_str().ok())
            .is_some_and(is_loopback_host);
        if !host_ok {
            return oai_error(StatusCode::FORBIDDEN, "invalid Host header");
        }
        if let Some(origin) = req.headers().get("origin") {
            let host = req.headers().get("host").and_then(|h| h.to_str().ok()).unwrap_or("");
            if !origin.to_str().is_ok_and(|o| origin_matches_host(o, host)) {
                return oai_error(StatusCode::FORBIDDEN, "cross-origin request blocked");
            }
        }
    }
    if let Some(ref expected) = st.cfg.api_key {
        let path = req.uri().path();
        if path.starts_with("/v1/") || path == "/metrics" {
            let bearer = req.headers().get("authorization").and_then(|v| v.to_str().ok()).and_then(|v| {
                let (scheme, token) = v.split_once(' ')?;
                scheme.eq_ignore_ascii_case("bearer").then_some(token)
            });
            let x_api = req.headers().get("x-api-key").and_then(|v| v.to_str().ok());
            let ok = bearer.is_some_and(|k| ct_eq(k, expected)) || x_api.is_some_and(|k| ct_eq(k, expected));
            if !ok {
                return oai_error(StatusCode::UNAUTHORIZED, "unauthorized");
            }
        }
    }
    next.run(req).await
}
