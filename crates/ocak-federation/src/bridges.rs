use ocak_gguf::preset::Presets;
use serde::Serialize;
use std::collections::VecDeque;
use std::io::BufRead;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

#[derive(Debug, Clone, Serialize)]
pub struct HipProbe {
    pub available: bool,
    pub library_path: Option<String>,
    pub detail: String,
}

pub fn hip_probe() -> HipProbe {
    #[cfg(windows)]
    let cands = ["amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"];
    #[cfg(not(windows))]
    let cands = ["libamdhip64.so.7", "libamdhip64.so", "/opt/rocm/lib/libamdhip64.so"];
    for cand in cands {
        if let Ok(lib) = unsafe { libloading::Library::new(cand) } {
            // Stays loaded: the LLVM inside ROCm aborts the process when it is unloaded and loaded again ("Option
            // 'ubsan-guard-checks' registered more than once"), and the server and `ocak hw` probe twice.
            std::mem::forget(lib);
            return HipProbe {
                available: true,
                library_path: Some(cand.to_string()),
                detail: format!("loaded {cand} dynamically"),
            };
        }
    }
    HipProbe {
        available: false,
        library_path: None,
        detail: "HIP runtime (libamdhip64) not installed; using native Vulkan".into(),
    }
}

pub struct LlamaBridgeHandle {
    pub model_id: String,
    pub port: u16,
    child: Child,
}

impl LlamaBridgeHandle {
    pub fn base_addr(&self) -> String {
        format!("127.0.0.1:{}", self.port)
    }

    pub fn stop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for LlamaBridgeHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

pub struct ManagedLlamaBridge {
    pub bin_path: PathBuf,
    pub lib_dir: PathBuf,
}

impl Default for ManagedLlamaBridge {
    fn default() -> Self {
        let root = std::env::var("LLAMA_CPP_DIR")
            .ok()
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                std::env::var("HOME")
                    .map(|h| PathBuf::from(h).join("llama.cpp"))
                    .unwrap_or_else(|_| PathBuf::from("./llama.cpp"))
            });
        let lib_dir = root.join("build/bin");
        Self {
            bin_path: lib_dir.join(format!("llama-server{}", std::env::consts::EXE_SUFFIX)),
            lib_dir,
        }
    }
}

impl ManagedLlamaBridge {
    pub fn available(&self) -> bool {
        self.bin_path.exists()
    }

    /// Spawns a dedicated loopback `llama-server` configured from `models-preset.ini`
    /// and waits until `/health` responds.
    pub async fn spawn_model(
        &self,
        model_id: &str,
        model_path: &Path,
        mmproj_path: Option<&Path>,
        presets: &Presets,
        port: u16,
    ) -> Result<LlamaBridgeHandle, String> {
        if !self.available() {
            return Err(format!("llama-server not found at {}", self.bin_path.display()));
        }
        let resolved = presets.resolve(model_id);
        let mut cmd = Command::new(&self.bin_path);
        // Prepend (not replace) the library search path so ROCm/CUDA libs already on it stay visible;
        // Windows resolves DLLs through PATH.
        let lib_var = if cfg!(windows) { "PATH" } else { "LD_LIBRARY_PATH" };
        let mut search = vec![self.lib_dir.clone()];
        if let Some(existing) = std::env::var_os(lib_var) {
            search.extend(std::env::split_paths(&existing));
        }
        if let Ok(joined) = std::env::join_paths(search) {
            cmd.env(lib_var, joined);
        }
        cmd.arg("-m")
            .arg(model_path)
            .args(["--host", "127.0.0.1", "--port", &port.to_string()])
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        if let Some(mm) = mmproj_path {
            cmd.arg("--mmproj").arg(mm);
        }
        if let Some(c) = presets.ctx_size(model_id) {
            cmd.args(["-c", c]);
        }
        if let Some(k) = resolved.get("cache-type-k") {
            cmd.args(["--cache-type-k", k]);
        }
        if let Some(v) = resolved.get("cache-type-v") {
            cmd.args(["--cache-type-v", v]);
        }
        if resolved.get("fa").map(|v| v == "1" || v == "on").unwrap_or(false) {
            cmd.args(["-fa", "on"]);
        }
        if let Some(ngl) = resolved.get("n-gpu-layers") {
            cmd.args(["-ngl", ngl]);
        }
        if let Some(moe) = resolved.get("n-cpu-moe") {
            cmd.args(["--n-cpu-moe", moe]);
        }
        if let Some(ub) = resolved.get("ub") {
            cmd.args(["-ub", ub]);
        }

        let child = cmd.spawn().map_err(|e| format!("spawn llama-server: {e}"))?;
        // Own the child right away: if this future is cancelled (or any path below returns early) the
        // handle's Drop kills the process instead of leaking a llama-server that holds VRAM.
        let mut handle = LlamaBridgeHandle {
            model_id: model_id.to_string(),
            port,
            child,
        };
        let log = handle.child.stderr.take().map(follow_log).unwrap_or_default();
        let deadline = Instant::now() + Duration::from_secs(60);
        let addr = format!("127.0.0.1:{port}");
        while Instant::now() < deadline {
            if let Ok(Some(st)) = handle.child.try_wait() {
                // Its last words may still be on their way.
                tokio::time::sleep(Duration::from_millis(100)).await;
                return Err(format!("llama-server exited early: {st}{}", last_lines(&log)));
            }
            // Each probe is bounded: a server that accepts the connection but stalls `/health` would otherwise hold
            // one probe for the request idle timeout (300 s), far past the deadline.
            let probe = http_request(&addr, "GET", "/health", "application/json", &[]);
            if let Ok(Ok((200, _))) = tokio::time::timeout(Duration::from_secs(2), probe).await {
                return Ok(handle);
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        Err(format!("llama-server health timeout{}", last_lines(&log)))
    }
}

/// Lines of the `llama-server` log that an error quotes.
const LOG_LINES: usize = 12;
type LogTail = Arc<Mutex<VecDeque<String>>>;

/// Reads the log of a `llama-server` until it ends (a full pipe would block it): every line goes to our own log at debug
/// level, the last ones are kept.
fn follow_log(err: impl std::io::Read + Send + 'static) -> LogTail {
    let tail = LogTail::default();
    let kept = Arc::clone(&tail);
    std::thread::spawn(move || {
        let mut r = std::io::BufReader::new(err);
        let mut raw = Vec::new();
        while matches!(r.read_until(b'\n', &mut raw), Ok(n) if n > 0) {
            let line = String::from_utf8_lossy(&raw).trim_end().to_string();
            raw.clear();
            tracing::debug!(target: "llama_server", "{line}");
            let mut t = kept.lock().unwrap_or_else(|e| e.into_inner());
            if t.len() == LOG_LINES {
                t.pop_front();
            }
            t.push_back(line);
        }
    });
    tail
}

fn last_lines(log: &LogTail) -> String {
    let t = log.lock().unwrap_or_else(|e| e.into_inner());
    t.iter().map(|l| format!("\n  {l}")).collect()
}

/// The next port for a `llama-server`, from 39100 to 40099, that nothing else listens on.
pub fn free_bridge_port(tried: &AtomicU64) -> Option<u16> {
    const PORTS: u64 = 1000;
    (0..PORTS)
        .map(|_| 39100 + (tried.fetch_add(1, Ordering::Relaxed) % PORTS) as u16)
        .find(|&p| std::net::TcpListener::bind(("127.0.0.1", p)).is_ok())
}

#[derive(Debug, Clone)]
pub struct MergenBridge {
    pub endpoint: String,
}

impl Default for MergenBridge {
    fn default() -> Self {
        let ep = std::env::var("MERGEN_SERVER_URL").unwrap_or_else(|_| "127.0.0.1:8088".into());
        Self {
            endpoint: ep.trim_start_matches("http://").to_string(),
        }
    }
}

impl MergenBridge {
    pub async fn forward_json(&self, path: &str, body: &[u8]) -> Result<(u16, Vec<u8>), String> {
        http_request(&self.endpoint, "POST", path, "application/json", body).await
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct StrataBridge {
    pub root: PathBuf,
    pub binary_present: bool,
    pub hip: HipProbe,
}

impl StrataBridge {
    pub fn probe() -> Self {
        let root = std::env::var("STRATA_DIR")
            .ok()
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                std::env::var("HOME")
                    .map(|h| PathBuf::from(h).join("Strata"))
                    .unwrap_or_else(|_| PathBuf::from("./Strata"))
            });
        Self {
            binary_present: root.join(format!("engine/strata{}", std::env::consts::EXE_SUFFIX)).exists(),
            root,
            hip: hip_probe(),
        }
    }
}

/// A streamed upstream response: status plus the body as it arrives (chunked transfer encoding is
/// decoded). The channel closes at the end of the body; an `Err` item reports a failed read.
pub struct StreamedResponse {
    pub status: u16,
    pub body: tokio::sync::mpsc::Receiver<Result<Vec<u8>, String>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ChunkState {
    Size,
    Data(usize),
    DataCrlf,
    Done,
}

/// Incremental decoder for HTTP/1.1 chunked bodies.
struct ChunkedDecoder {
    buf: Vec<u8>,
    state: ChunkState,
}

impl ChunkedDecoder {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            state: ChunkState::Size,
        }
    }

    /// Feeds raw bytes and returns the payload decoded so far.
    fn feed(&mut self, data: &[u8]) -> Result<Vec<u8>, String> {
        self.buf.extend_from_slice(data);
        let mut out = Vec::new();
        loop {
            match self.state {
                ChunkState::Done => break,
                ChunkState::Size => {
                    let Some(eol) = self.buf.windows(2).position(|w| w == b"\r\n") else {
                        if self.buf.len() > 4096 {
                            return Err("chunk size line too long".into());
                        }
                        break;
                    };
                    let line = String::from_utf8_lossy(&self.buf[..eol]).into_owned();
                    let hex = line.split(';').next().unwrap_or("").trim();
                    let size = usize::from_str_radix(hex, 16).map_err(|_| format!("bad chunk size {hex:?}"))?;
                    self.buf.drain(..eol + 2);
                    self.state = if size == 0 { ChunkState::Done } else { ChunkState::Data(size) };
                }
                ChunkState::Data(n) => {
                    let take = n.min(self.buf.len());
                    if take == 0 {
                        break;
                    }
                    out.extend(self.buf.drain(..take));
                    self.state = if take == n {
                        ChunkState::DataCrlf
                    } else {
                        ChunkState::Data(n - take)
                    };
                }
                ChunkState::DataCrlf => {
                    if self.buf.len() < 2 {
                        break;
                    }
                    if &self.buf[..2] != b"\r\n" {
                        return Err("malformed chunk terminator".into());
                    }
                    self.buf.drain(..2);
                    self.state = ChunkState::Size;
                }
            }
        }
        Ok(out)
    }

    fn is_done(&self) -> bool {
        self.state == ChunkState::Done
    }
}

/// Rejects values that could split or smuggle an HTTP request line / header.
fn check_http_field(name: &str, v: &str) -> Result<(), String> {
    if v.contains(['\r', '\n', '\0']) {
        return Err(format!("invalid {name}: control characters not allowed"));
    }
    Ok(())
}

/// POSTs `body` and returns as soon as the response headers are in; the body is relayed through the
/// returned channel while it is generated (used to stream llama-server's SSE token by token).
pub async fn http_post_stream(
    addr: &str,
    path: &str,
    content_type: &str,
    body: &[u8],
    headers: &[(&str, &str)],
) -> Result<StreamedResponse, String> {
    check_http_field("addr", addr)?;
    check_http_field("path", path)?;
    check_http_field("content_type", content_type)?;
    let mut stream = tokio::time::timeout(Duration::from_secs(10), TcpStream::connect(addr))
        .await
        .map_err(|_| format!("connect {addr}: timed out"))?
        .map_err(|e| format!("connect {addr}: {e}"))?;
    let extra: String = headers
        .iter()
        .filter(|(k, v)| !k.contains(['\r', '\n']) && !v.contains(['\r', '\n']))
        .map(|(k, v)| format!("{k}: {v}\r\n"))
        .collect();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n{extra}Connection: close\r\n\r\n",
        body.len()
    );
    tokio::time::timeout(Duration::from_secs(30), async {
        stream.write_all(req.as_bytes()).await?;
        stream.write_all(body).await
    })
    .await
    .map_err(|_| format!("http write POST {addr}{path}: timed out"))?
    .map_err(|e| e.to_string())?;

    let idle = Duration::from_secs(300);
    let mut head = Vec::new();
    let mut chunk = [0u8; 8192];
    let split = loop {
        if let Some(p) = head.windows(4).position(|w| w == b"\r\n\r\n") {
            break p;
        }
        if head.len() > 64 * 1024 {
            return Err("upstream response header too large".into());
        }
        let n = tokio::time::timeout(idle, stream.read(&mut chunk))
            .await
            .map_err(|_| format!("http read POST {addr}{path}: idle timeout"))?
            .map_err(|e| e.to_string())?;
        if n == 0 {
            return Err("upstream closed the connection before sending headers".into());
        }
        head.extend_from_slice(&chunk[..n]);
    };
    let head_text = String::from_utf8_lossy(&head[..split]).into_owned();
    let status = head_text
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .ok_or("bad upstream status line")?;
    let chunked = head_text.lines().any(|l| {
        let l = l.to_ascii_lowercase();
        l.starts_with("transfer-encoding:") && l.contains("chunked")
    });
    let leftover = head[split + 4..].to_vec();
    let (tx, rx) = tokio::sync::mpsc::channel(256);
    tokio::spawn(async move {
        let mut dec = ChunkedDecoder::new();
        let mut first = Some(leftover);
        loop {
            let data = match first.take() {
                Some(d) if !d.is_empty() => d,
                Some(_) => continue,
                None => match tokio::time::timeout(idle, stream.read(&mut chunk)).await {
                    Ok(Ok(0)) => break,
                    Ok(Ok(n)) => chunk[..n].to_vec(),
                    Ok(Err(e)) => {
                        let _ = tx.send(Err(e.to_string())).await;
                        break;
                    }
                    Err(_) => {
                        let _ = tx.send(Err("upstream idle timeout".into())).await;
                        break;
                    }
                },
            };
            let out = if chunked {
                match dec.feed(&data) {
                    Ok(o) => o,
                    Err(e) => {
                        let _ = tx.send(Err(e)).await;
                        break;
                    }
                }
            } else {
                data
            };
            if !out.is_empty() && tx.send(Ok(out)).await.is_err() {
                break; // client went away: dropping the socket cancels the upstream request
            }
            if chunked && dec.is_done() {
                break;
            }
        }
    });
    Ok(StreamedResponse { status, body: rx })
}

#[cfg(test)]
mod stream_tests {
    use super::*;

    #[test]
    fn chunked_decoder_handles_split_input() {
        let wire = b"5\r\nhello\r\n6;ext=1\r\n world\r\n0\r\n\r\n";
        for step in [1usize, 2, 3, 7, wire.len()] {
            let mut d = ChunkedDecoder::new();
            let mut out = Vec::new();
            for part in wire.chunks(step) {
                out.extend(d.feed(part).unwrap());
            }
            assert_eq!(out, b"hello world", "step {step}");
            assert!(d.is_done());
        }
        assert!(ChunkedDecoder::new().feed(b"zz\r\n").is_err());
    }

    #[tokio::test]
    async fn streams_chunks_before_the_response_ends() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let (go_tx, go_rx) = tokio::sync::oneshot::channel::<()>();
        tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf).await;
            sock.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")
                .await
                .unwrap();
            sock.write_all(b"9\r\ndata: one\r\n").await.unwrap();
            let _ = go_rx.await; // the second piece is only sent once the client saw the first
            sock.write_all(b"9\r\ndata: two\r\n0\r\n\r\n").await.unwrap();
        });
        let mut r = http_post_stream(&addr, "/x", "application/json", b"{}", &[]).await.unwrap();
        assert_eq!(r.status, 200);
        let first = r.body.recv().await.unwrap().unwrap();
        assert_eq!(first, b"data: one");
        go_tx.send(()).unwrap();
        let second = r.body.recv().await.unwrap().unwrap();
        assert_eq!(second, b"data: two");
        assert!(r.body.recv().await.is_none());
    }
}

/// Minimal async HTTP/1.1 client over `TcpStream` with connect + idle-read timeouts
/// (safe for long-running llama-server / mergen fleet generations).
pub async fn http_request(addr: &str, method: &str, path: &str, content_type: &str, body: &[u8]) -> Result<(u16, Vec<u8>), String> {
    http_request_with_headers(addr, method, path, content_type, body, &[]).await
}

/// `http_request` with extra request headers (e.g. `Authorization`).
pub async fn http_request_with_headers(
    addr: &str,
    method: &str,
    path: &str,
    content_type: &str,
    body: &[u8],
    headers: &[(&str, &str)],
) -> Result<(u16, Vec<u8>), String> {
    for (n, v) in [("addr", addr), ("method", method), ("path", path), ("content_type", content_type)] {
        check_http_field(n, v)?;
    }
    let connect_timeout = Duration::from_secs(10);
    let write_timeout = Duration::from_secs(30);
    let read_idle_timeout = Duration::from_secs(300);
    let mut stream = tokio::time::timeout(connect_timeout, TcpStream::connect(addr))
        .await
        .map_err(|_| format!("connect {addr}: timed out"))?
        .map_err(|e| format!("connect {addr}: {e}"))?;
    let extra: String = headers
        .iter()
        .filter(|(k, v)| !k.contains(['\r', '\n']) && !v.contains(['\r', '\n']))
        .map(|(k, v)| format!("{k}: {v}\r\n"))
        .collect();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n{extra}Connection: close\r\n\r\n",
        body.len()
    );
    tokio::time::timeout(write_timeout, async {
        stream.write_all(req.as_bytes()).await?;
        if !body.is_empty() {
            stream.write_all(body).await?;
        }
        Ok::<(), std::io::Error>(())
    })
    .await
    .map_err(|_| format!("http write {method} {addr}{path}: timed out"))?
    .map_err(|e| e.to_string())?;

    let mut resp = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        let n = tokio::time::timeout(read_idle_timeout, stream.read(&mut chunk))
            .await
            .map_err(|_| format!("http read {method} {addr}{path}: idle timeout"))?
            .map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        if resp.len() + n > MAX_RESPONSE_BYTES {
            return Err(format!(
                "http read {method} {addr}{path}: response larger than {MAX_RESPONSE_BYTES} bytes"
            ));
        }
        resp.extend_from_slice(&chunk[..n]);
    }
    let split = resp
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response".to_string())?;
    let head = String::from_utf8_lossy(&resp[..split]);
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(500);
    let body = &resp[split + 4..];
    let chunked = head.lines().skip(1).any(|l| {
        l.split_once(':')
            .is_some_and(|(k, v)| k.trim().eq_ignore_ascii_case("transfer-encoding") && v.to_ascii_lowercase().contains("chunked"))
    });
    let body = if chunked { decode_chunked(body)? } else { body.to_vec() };
    Ok((status, body))
}

/// Cap on a buffered bridge response (they are JSON replies from a local llama-server).
const MAX_RESPONSE_BYTES: usize = 256 << 20;

/// Decodes an HTTP/1.1 `Transfer-Encoding: chunked` body (trailers ignored).
fn decode_chunked(mut b: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(b.len());
    loop {
        let eol = b.windows(2).position(|w| w == b"\r\n").ok_or("malformed chunked body")?;
        let line = std::str::from_utf8(&b[..eol]).map_err(|_| "malformed chunk size")?;
        let size = usize::from_str_radix(line.split(';').next().unwrap_or("").trim(), 16).map_err(|_| "malformed chunk size")?;
        b = &b[eol + 2..];
        if size == 0 {
            return Ok(out);
        }
        let end = size.checked_add(2).ok_or("malformed chunk size")?;
        if b.len() < end || &b[size..end] != b"\r\n" {
            return Err("truncated chunked body".into());
        }
        out.extend_from_slice(&b[..size]);
        b = &b[end..];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn chunked_bodies_decode() {
        assert_eq!(
            decode_chunked(b"4\r\nWiki\r\n6;ext=1\r\npedia \r\n0\r\n\r\n").unwrap(),
            b"Wikipedia "
        );
        assert!(decode_chunked(b"5\r\nabc").is_err());
    }
    #[test]
    fn bridge_ports_in_use_are_skipped() {
        let tried = AtomicU64::new(500);
        let first = free_bridge_port(&tried).unwrap();
        let _taken = std::net::TcpListener::bind(("127.0.0.1", first));
        tried.store(u64::from(first) - 39100, Ordering::Relaxed);
        let next = free_bridge_port(&tried).unwrap();
        assert!(next != first && (39100..40100).contains(&next));
        tried.store(999, Ordering::Relaxed);
        assert!((39100..40100).contains(&free_bridge_port(&tried).unwrap()));
    }
    #[cfg(unix)]
    #[tokio::test]
    async fn a_llama_server_that_fails_says_why() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("ocak-bridge-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let bin = dir.join("llama-server");
        std::fs::write(&bin, "#!/bin/sh\necho 'error: out of memory' >&2\nexit 3\n").unwrap();
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
        let b = ManagedLlamaBridge {
            bin_path: bin,
            lib_dir: dir.clone(),
        };
        let r = b.spawn_model("m", Path::new("m.gguf"), None, &Presets::default(), 39099).await;
        let _ = std::fs::remove_dir_all(&dir);
        let e = r.err().unwrap();
        assert!(e.contains("exited early") && e.contains("out of memory"), "{e}");
    }
    #[test]
    fn hip_probe_does_not_panic() {
        let p = hip_probe();
        assert!(!p.detail.is_empty());
        // Again: with ROCm installed the second probe used to abort the process.
        assert_eq!(hip_probe().available, p.available);
    }
}
