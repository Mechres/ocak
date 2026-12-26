//! `ocak chat`: a terminal chat against ocakd (starting a private one when none is running).
//!
//! It stays a plain scrolling transcript, so the terminal's scrollback, search and copy keep working. Reply text goes
//! to stdout untouched apart from colour; everything else (prompt, labels, spinner, stats) goes to stderr. On a
//! terminal, Markdown in the reply is coloured as it streams: headings, list markers, `**bold**`, `inline code` and
//! fenced code blocks. Ctrl+C stops a reply; at the prompt it quits.

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, IsTerminal, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub struct ChatOpts {
    pub addr: String,
    pub model: Option<String>,
    pub system: Option<String>,
    pub api_key: Option<String>,
    pub models_dir: Option<PathBuf>,
    pub max_ctx: usize,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
}

/// Colours, or empty strings when they are off.
#[derive(Clone, Copy)]
struct Pal {
    reset: &'static str,
    bold: &'static str,
    dim: &'static str,
    italic: &'static str,
    red: &'static str,
    green: &'static str,
    yellow: &'static str,
    cyan: &'static str,
    magenta: &'static str,
}

impl Pal {
    fn new(on: bool) -> Self {
        if on {
            Pal {
                reset: "\x1b[0m",
                bold: "\x1b[1m",
                dim: "\x1b[2m",
                italic: "\x1b[3m",
                red: "\x1b[31m",
                green: "\x1b[32m",
                yellow: "\x1b[33m",
                cyan: "\x1b[36m",
                magenta: "\x1b[35m",
            }
        } else {
            Pal {
                reset: "",
                bold: "",
                dim: "",
                italic: "",
                red: "",
                green: "",
                yellow: "",
                cyan: "",
                magenta: "",
            }
        }
    }
}

fn colour_on(tty: bool) -> bool {
    tty && std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty())
}

// Ctrl+C: while a reply streams it only asks the stream to stop; at the prompt it ends the chat (and the private
// server, which sits in its own process group and so does not get the terminal's SIGINT itself).
static STREAMING: AtomicBool = AtomicBool::new(false);
static STOP: AtomicBool = AtomicBool::new(false);
static SERVER_PID: AtomicI32 = AtomicI32::new(0);

#[cfg(unix)]
extern "C" fn on_sigint(_: libc::c_int) {
    if STREAMING.load(Ordering::SeqCst) {
        STOP.store(true, Ordering::SeqCst);
        return;
    }
    // Only async-signal-safe calls from here on.
    let pid = SERVER_PID.load(Ordering::SeqCst);
    unsafe {
        if pid > 0 {
            libc::kill(pid, libc::SIGKILL);
        }
        let msg = b"\x1b[0m\n";
        libc::write(2, msg.as_ptr().cast(), msg.len());
        libc::_exit(130);
    }
}

#[cfg(unix)]
fn install_sigint() {
    // SAFETY: the handler only touches atomics and async-signal-safe libc calls.
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = on_sigint as *const () as usize;
        // Restart interrupted reads: Ctrl+C is handled by polling STOP, not by failing a read.
        sa.sa_flags = libc::SA_RESTART;
        libc::sigemptyset(&mut sa.sa_mask);
        libc::sigaction(libc::SIGINT, &sa, std::ptr::null_mut());
    }
}

#[cfg(not(unix))]
fn install_sigint() {}

/// A server we started ourselves; killed when the chat ends.
struct Spawned(Child);
impl Drop for Spawned {
    fn drop(&mut self) {
        SERVER_PID.store(0, Ordering::SeqCst);
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn get(agent: &ureq::Agent, base: &str, path: &str, key: &Option<String>) -> Result<ureq::http::Response<ureq::Body>> {
    let mut r = agent.get(&format!("{base}{path}"));
    if let Some(k) = key {
        r = r.header("Authorization", &format!("Bearer {k}"));
    }
    Ok(r.call()?)
}

fn healthy(agent: &ureq::Agent, base: &str) -> bool {
    agent
        .get(&format!("{base}/health"))
        .call()
        .map(|r| r.status().as_u16() == 200)
        .unwrap_or(false)
}

fn start_server(opts: &ChatOpts, port: &str) -> Result<Spawned> {
    let exe = std::env::current_exe()
        .ok()
        .map(|p| p.with_file_name(format!("ocakd{}", std::env::consts::EXE_SUFFIX)));
    let program = exe.filter(|p| p.exists()).unwrap_or_else(|| PathBuf::from("ocakd"));
    let mut cmd = Command::new(&program);
    cmd.args(["--host", "127.0.0.1", "--port", port, "--max-ctx", &opts.max_ctx.to_string()]);
    if let Some(d) = &opts.models_dir {
        cmd.arg("--models-dir").arg(d);
    }
    if let Some(k) = &opts.api_key {
        // Through the environment, not argv: other local users can read a process's command line.
        cmd.env("OCAK_API_KEY", k);
    }
    cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    // Its own process group: Ctrl+C in the terminal stops a reply, not the server.
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut cmd, 0);
    let child = cmd
        .spawn()
        .with_context(|| format!("starting {} (is ocakd installed next to ocak?)", program.display()))?;
    SERVER_PID.store(child.id() as i32, Ordering::SeqCst);
    Ok(Spawned(child))
}

/// A model as `/v1/models` lists it.
struct ModelInfo {
    id: String,
    /// Served context; only the loaded model has one.
    max_ctx: Option<u64>,
    quant: String,
    size_bytes: u64,
}

fn list_models(agent: &ureq::Agent, base: &str, key: &Option<String>) -> Result<Vec<ModelInfo>> {
    let mut listing = get(agent, base, "/v1/models", key)?;
    if listing.status().as_u16() == 401 {
        bail!("the server wants an API key (--api-key or OCAK_API_KEY)");
    }
    let v: Value = listing.body_mut().read_json()?;
    Ok(v["data"]
        .as_array()
        .map(|a| {
            a.iter()
                // Speech-to-text models list only `audio`.
                .filter(|m| {
                    m["ocak"]["modalities"]
                        .as_array()
                        .is_none_or(|l| l.is_empty() || l.iter().any(|x| x == "text"))
                })
                .filter_map(|m| {
                    Some(ModelInfo {
                        id: m["id"].as_str()?.to_string(),
                        max_ctx: m["ocak"]["max_ctx"].as_u64(),
                        quant: m["ocak"]["quant"].as_str().unwrap_or("").to_string(),
                        size_bytes: m["ocak"]["size_bytes"].as_u64().unwrap_or(0),
                    })
                })
                .collect()
        })
        .unwrap_or_default())
}

fn choose_model(models: &[ModelInfo], p: &Pal) -> Result<String> {
    match models {
        [] => bail!("the server has no models; get one with `ocak pull owner/repo`"),
        [m] => Ok(m.id.clone()),
        _ => {
            if let Some(m) = models.iter().find(|m| m.max_ctx.is_some()) {
                eprintln!("{}using the loaded model (pass a model name to pick another){}", p.dim, p.reset);
                return Ok(m.id.clone());
            }
            eprintln!("{}Which model?{}", p.bold, p.reset);
            for (i, m) in models.iter().enumerate() {
                eprintln!(
                    "  {}{:>2}{}  {}  {}{} · {:.1} GiB{}",
                    p.cyan,
                    i + 1,
                    p.reset,
                    m.id,
                    p.dim,
                    m.quant,
                    m.size_bytes as f64 / (1u64 << 30) as f64,
                    p.reset
                );
            }
            loop {
                eprint!("{}{}choose 1-{} ›{} ", p.bold, p.cyan, models.len(), p.reset);
                let _ = std::io::stderr().flush();
                let mut l = String::new();
                if std::io::stdin().read_line(&mut l)? == 0 {
                    bail!("no model chosen");
                }
                if let Some(m) = l.trim().parse::<usize>().ok().and_then(|n| models.get(n.wrapping_sub(1))) {
                    return Ok(m.id.clone());
                }
            }
        }
    }
}

fn post(agent: &ureq::Agent, base: &str, path: &str, key: &Option<String>, body: &Value) -> Result<Value> {
    let mut r = agent.post(&format!("{base}{path}"));
    if let Some(k) = key {
        r = r.header("Authorization", &format!("Bearer {k}"));
    }
    let mut r = r.send_json(body)?;
    let v: Value = r.body_mut().read_json().unwrap_or_default();
    if r.status().as_u16() != 200 {
        bail!("{}", v["error"]["message"].as_str().unwrap_or("the server refused the request"));
    }
    Ok(v)
}

fn gb(v: &Value) -> f64 {
    v.as_f64().unwrap_or(0.0) / 1e9
}

/// How a load would run, from the server's fit report.
fn fit_words(fit: &Value) -> &'static str {
    match fit["verdict"].as_str() {
        Some("fits") => "fits in the GPU",
        Some("cpu") => "runs on the CPU",
        _ => "runs from the GPU and RAM",
    }
}

/// `61.2 MB/s, 4 min left`.
fn pace(done: u64, total: u64, speed: u64) -> String {
    if speed == 0 {
        return String::new();
    }
    let s = total.saturating_sub(done) / speed;
    let left = match s {
        0..=99 => format!("{} s", s.max(1)),
        100..=5399 => format!("{} min", (s + 30) / 60),
        _ => format!("{:.1} h", s as f64 / 3600.0),
    };
    format!("{:.1} MB/s, {left} left", speed as f64 / 1e6)
}

/// First start: the server has no models, so offer the ones it picks for this PC and download the chosen one.
/// `None`: this server has no picks (an older one, or nothing suits the PC).
fn first_model(agent: &ureq::Agent, base: &str, key: &Option<String>, p: &Pal, fancy: bool, private: bool) -> Result<Option<String>> {
    let mut r = get(agent, base, "/v1/ocak/starter", key)?;
    if r.status().as_u16() != 200 {
        return Ok(None);
    }
    let v: Value = r.body_mut().read_json()?;
    let picks = v["picks"].as_array().cloned().unwrap_or_default();
    if picks.is_empty() {
        return Ok(None);
    }
    eprintln!("{}No models yet. These suit this PC:{}\n", p.bold, p.reset);
    for (i, k) in picks.iter().enumerate() {
        let mut facts = vec![format!("{:.1} GB download", gb(&k["bytes"])), fit_words(&k["fit"]).to_string()];
        if k["vision"] == true {
            facts.push("sees images".into());
        }
        if k["audio"] == true {
            facts.push("hears audio".into());
        }
        let name = k["name"].as_str().unwrap_or("?");
        eprintln!(
            "  {}{}{}  {}{name}{}  {}{}{}",
            p.cyan,
            i + 1,
            p.reset,
            p.bold,
            p.reset,
            p.dim,
            facts.join(" · "),
            p.reset
        );
        eprintln!("     {}", k["about"].as_str().unwrap_or(""));
    }
    eprintln!();
    let pick = loop {
        let range = if picks.len() == 1 {
            "1".to_string()
        } else {
            format!("1-{}", picks.len())
        };
        eprint!("{}{}download {range}, or q to quit ›{} ", p.bold, p.cyan, p.reset);
        let _ = std::io::stderr().flush();
        let mut l = String::new();
        if std::io::stdin().read_line(&mut l)? == 0 || matches!(l.trim(), "q" | "quit") {
            bail!("no model chosen; `ocak pull owner/repo` gets any other one");
        }
        if let Some(k) = l.trim().parse::<usize>().ok().and_then(|n| picks.get(n.wrapping_sub(1))) {
            break k;
        }
    };
    let model = pick["model"].as_str().unwrap_or_default().to_string();
    let jobs = || -> Result<Vec<Value>> {
        let v: Value = get(agent, base, "/v1/ocak/hf/downloads", key)?.body_mut().read_json()?;
        Ok(v["downloads"].as_array().cloned().unwrap_or_default())
    };
    // The same model may be on its way already (started in the web page, or by a chat that was closed): follow that one.
    let running = jobs()?.into_iter().find(|j| {
        matches!(j["state"].as_str(), Some("queued" | "running" | "verifying"))
            && j["files"].as_array().is_some_and(|f| f.iter().any(|f| f["model"] == pick["model"]))
    });
    let job = match running {
        Some(j) => j,
        None => post(
            agent,
            base,
            "/v1/ocak/hf/download",
            key,
            &json!({ "repo": pick["repo"], "files": pick["files"] }),
        )?,
    };
    let id = job["id"].clone();
    let note = if private {
        "Ctrl+C stops the download; choose the same model again to continue it."
    } else {
        "The server does the download: Ctrl+C only leaves this view."
    };
    eprintln!("{}{note}{}", p.dim, p.reset);
    let mut last = Instant::now() - Duration::from_secs(60);
    loop {
        let Some(job) = jobs()?.into_iter().find(|j| j["id"] == id) else {
            bail!("the server dropped the download")
        };
        let (done, total) = (job["done"].as_u64().unwrap_or(0), job["total"].as_u64().unwrap_or(0));
        let state = job["state"].as_str().unwrap_or("");
        let line = match state {
            "done" => {
                if fancy {
                    eprint!("\r\x1b[K");
                }
                return Ok(Some(model));
            }
            "failed" | "cancelled" | "interrupted" => {
                if fancy {
                    eprintln!();
                }
                bail!("the download stopped: {}", job["error"].as_str().unwrap_or(state));
            }
            "verifying" => "checking the files".to_string(),
            _ => pace(done, total, job["speed"].as_u64().unwrap_or(0)),
        };
        let pct = (done * 100).checked_div(total).unwrap_or(0);
        let text = format!("{pct:>3} %  {:.1} of {:.1} GB  {line}", done as f64 / 1e9, total as f64 / 1e9);
        if fancy {
            eprint!("\r{}{text}{}\x1b[K", p.dim, p.reset);
            let _ = std::io::stderr().flush();
        } else if last.elapsed() > Duration::from_secs(15) {
            eprintln!("{text}");
            last = Instant::now();
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}

/// Streaming Markdown colouring. It never holds back more than a few characters: the start of a line until it is
/// clear whether it opens a fence, heading or list item, and a single `*` until the next character shows whether it
/// is `**`. The text itself is left as it is (markers stay), so what is copied out of the terminal is the reply.
#[derive(Default)]
struct Md {
    pending: String,
    line_start: bool,
    bold: bool,
    code: bool,
    heading: bool,
    fence: bool,
    /// Inside the opening or closing fence line itself.
    fence_line: bool,
}

impl Md {
    fn new() -> Self {
        Md {
            line_start: true,
            ..Default::default()
        }
    }

    fn style(&self, p: &Pal) -> String {
        let mut s = String::from(p.reset);
        if self.fence {
            s.push_str(p.yellow);
            return s;
        }
        if self.heading {
            s.push_str(p.bold);
            s.push_str(p.magenta);
        }
        if self.bold {
            s.push_str(p.bold);
        }
        if self.code {
            s.push_str(p.cyan);
        }
        s
    }

    fn feed(&mut self, chunk: &str, p: &Pal) -> String {
        self.pending.push_str(chunk);
        let chars: Vec<char> = self.pending.chars().collect();
        let n = chars.len();
        let mut out = String::new();
        let mut i = 0;
        while i < n {
            if self.fence_line {
                // The fence line (``` and its language) is shown dim, as it is.
                match chars[i] {
                    '\n' => {
                        self.fence_line = false;
                        self.line_start = true;
                        out.push_str(&self.style(p));
                        out.push('\n');
                    }
                    c => out.push(c),
                }
                i += 1;
                continue;
            }
            if self.line_start {
                // Leading spaces, then a marker: wait until the line shows which it is.
                let indent = chars[i..].iter().take_while(|c| **c == ' ').count();
                let j = i + indent;
                if j >= n {
                    break;
                }
                let rest: String = chars[j..n.min(j + 3)].iter().collect();
                if rest.len() < 3 && "```".starts_with(&rest) && j + rest.chars().count() == n {
                    break;
                }
                if rest == "```" {
                    self.fence = !self.fence;
                    self.fence_line = true;
                    self.line_start = false;
                    out.push_str(p.reset);
                    out.push_str(p.dim);
                    out.extend(&chars[i..j + 3]);
                    i = j + 3;
                    continue;
                }
                if self.fence {
                    self.line_start = false;
                    continue;
                }
                match chars[j] {
                    '#' => {
                        let hashes = chars[j..].iter().take_while(|c| **c == '#').count();
                        if j + hashes >= n {
                            break;
                        }
                        if chars[j + hashes] == ' ' {
                            self.heading = true;
                            out.extend(&chars[i..j]);
                            out.push_str(&self.style(p));
                            out.extend(&chars[j..j + hashes + 1]);
                            i = j + hashes + 1;
                        }
                    }
                    '-' | '*' | '+' => {
                        if j + 1 >= n {
                            break;
                        }
                        if chars[j + 1] == ' ' {
                            out.extend(&chars[i..j]);
                            out.push_str(p.cyan);
                            out.push(chars[j]);
                            out.push_str(&self.style(p));
                            out.push(' ');
                            i = j + 2;
                        }
                    }
                    c if c.is_ascii_digit() => {
                        let digits = chars[j..].iter().take_while(|c| c.is_ascii_digit()).count();
                        if j + digits + 1 >= n {
                            break;
                        }
                        if chars[j + digits] == '.' && chars[j + digits + 1] == ' ' {
                            out.extend(&chars[i..j]);
                            out.push_str(p.cyan);
                            out.extend(&chars[j..j + digits + 1]);
                            out.push_str(&self.style(p));
                            out.push(' ');
                            i = j + digits + 2;
                        }
                    }
                    _ => {}
                }
                self.line_start = false;
                continue;
            }
            let c = chars[i];
            if c == '\n' {
                // Inline styles end with the line, so an unpaired marker cannot colour the rest of the reply.
                self.heading = false;
                self.bold = false;
                self.code = false;
                self.line_start = true;
                out.push_str(&self.style(p));
                out.push('\n');
                i += 1;
                continue;
            }
            if self.fence {
                out.push(c);
                i += 1;
                continue;
            }
            match c {
                '`' => {
                    if self.code {
                        out.push(c);
                        self.code = false;
                        out.push_str(&self.style(p));
                    } else {
                        self.code = true;
                        out.push_str(&self.style(p));
                        out.push(c);
                    }
                }
                '*' if !self.code => {
                    if i + 1 >= n {
                        break;
                    }
                    if chars[i + 1] == '*' {
                        if self.bold {
                            out.push_str("**");
                            self.bold = false;
                            out.push_str(&self.style(p));
                        } else {
                            self.bold = true;
                            out.push_str(&self.style(p));
                            out.push_str("**");
                        }
                        i += 2;
                        continue;
                    }
                    out.push(c);
                }
                _ => out.push(c),
            }
            i += 1;
        }
        self.pending = chars[i..].iter().collect();
        out
    }

    /// Whatever is still held back, then plain style.
    fn finish(&mut self, p: &Pal) -> String {
        let mut s = std::mem::take(&mut self.pending);
        s.push_str(p.reset);
        *self = Md::new();
        s
    }
}

/// The status line shown while the reply has not started: a spinner and the time waited.
struct Spinner {
    state: Arc<Mutex<Option<String>>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Spinner {
    fn start(label: &str, p: Pal, on: bool) -> Self {
        let state = Arc::new(Mutex::new(on.then(|| label.to_string())));
        let st = state.clone();
        let handle = on.then(|| {
            std::thread::spawn(move || {
                const FRAMES: [char; 10] = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];
                let t0 = Instant::now();
                for k in 0.. {
                    {
                        let g = st.lock().unwrap();
                        let Some(label) = g.as_ref() else { break };
                        let stop = if STOP.load(Ordering::SeqCst) { " · stopping…" } else { "" };
                        eprint!(
                            "\r{}{}{}{} {label} {:.1} s{stop}{}\x1b[K",
                            p.reset,
                            p.cyan,
                            FRAMES[k % FRAMES.len()],
                            p.dim,
                            t0.elapsed().as_secs_f64(),
                            p.reset
                        );
                        let _ = std::io::stderr().flush();
                    }
                    std::thread::sleep(Duration::from_millis(80));
                }
            })
        });
        Spinner { state, handle }
    }

    /// Stops it and clears its line; output can go on from the start of that line.
    fn stop(&mut self) {
        let was_on = self.state.lock().unwrap().take().is_some();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        if was_on {
            eprint!("\r\x1b[K");
            let _ = std::io::stderr().flush();
        }
    }
}

impl Drop for Spinner {
    fn drop(&mut self) {
        self.stop();
    }
}

struct Ui {
    p: Pal,
    /// Markdown colouring and the spinner: only when both streams are a terminal.
    fancy: bool,
}

/// What one reply cost.
struct ReplyStats {
    completion: Option<u64>,
    prompt: Option<u64>,
    first: Option<Duration>,
    gen_secs: f64,
    stopped: bool,
}

/// Streams one reply; returns the visible assistant text.
fn stream_reply(
    agent: &ureq::Agent,
    base: &str,
    opts: &ChatOpts,
    model: &str,
    messages: &[Value],
    ui: &Ui,
) -> Result<(String, ReplyStats)> {
    let p = &ui.p;
    let mut body = json!({
        "model": model, "messages": messages, "stream": true,
        "stream_options": {"include_usage": true},
    });
    if let Some(n) = opts.max_tokens {
        body["max_tokens"] = json!(n);
    }
    if let Some(t) = opts.temperature {
        body["temperature"] = json!(t);
    }
    STOP.store(false, Ordering::SeqCst);
    STREAMING.store(true, Ordering::SeqCst);
    let _streaming = scopeguard(|| STREAMING.store(false, Ordering::SeqCst));
    let mut spin = Spinner::start("reading the prompt", *p, ui.fancy);

    let mut req = agent.post(&format!("{base}/v1/chat/completions"));
    if let Some(k) = &opts.api_key {
        req = req.header("Authorization", &format!("Bearer {k}"));
    }
    let start = Instant::now();
    let mut resp = req.send_json(&body)?;
    if resp.status().as_u16() != 200 {
        spin.stop();
        let status = resp.status();
        let text = resp.body_mut().read_to_string().unwrap_or_default();
        let msg = serde_json::from_str::<Value>(&text)
            .ok()
            .and_then(|v| v["error"]["message"].as_str().map(str::to_string))
            .unwrap_or(text);
        bail!("server returned {status}: {msg}");
    }
    let mut text = String::new();
    let mut thinking = false;
    let mut first = None::<Instant>;
    let mut stats = ReplyStats {
        completion: None,
        prompt: None,
        first: None,
        gen_secs: 0.0,
        stopped: false,
    };
    let mut md = Md::new();
    let mut out = std::io::stdout();
    for line in BufReader::new(resp.body_mut().as_reader()).lines() {
        if STOP.load(Ordering::SeqCst) {
            stats.stopped = true;
            break;
        }
        let line = line?;
        let Some(data) = line.strip_prefix("data:").map(str::trim) else {
            continue;
        };
        if data == "[DONE]" {
            break;
        }
        let Ok(v) = serde_json::from_str::<Value>(data) else { continue };
        if let Some(n) = v["usage"]["completion_tokens"].as_u64() {
            stats.completion = Some(n);
        }
        if let Some(n) = v["usage"]["prompt_tokens"].as_u64() {
            stats.prompt = Some(n);
        }
        let delta = &v["choices"][0]["delta"];
        if let Some(r) = delta["reasoning_content"].as_str().filter(|r| !r.is_empty()) {
            if first.is_none() {
                first = Some(Instant::now());
                spin.stop();
            }
            if !thinking {
                eprintln!("{}{}┊ thinking{}", p.dim, p.italic, p.reset);
                thinking = true;
            }
            // Reasoning is shown dim, on stderr: it is not part of the reply.
            eprint!("{}{}{}", p.dim, printable(r), p.reset);
            let _ = std::io::stderr().flush();
        }
        if let Some(c) = delta["content"].as_str().filter(|c| !c.is_empty()) {
            if first.is_none() {
                first = Some(Instant::now());
                spin.stop();
            }
            if thinking {
                eprintln!("\n{}{}┊ answer{}", p.dim, p.italic, p.reset);
                thinking = false;
            }
            let c = printable(c);
            if ui.fancy {
                write!(out, "{}", md.feed(&c, p))?;
            } else {
                write!(out, "{c}")?;
            }
            text.push_str(&c);
            out.flush()?;
        }
    }
    spin.stop();
    if ui.fancy {
        write!(out, "{}", md.finish(p))?;
    }
    if thinking {
        eprint!("{}", p.reset);
    }
    writeln!(out)?;
    out.flush()?;
    if let Some(f) = first {
        stats.first = Some(f - start);
        stats.gen_secs = f.elapsed().as_secs_f64().max(1e-3);
    }
    Ok((text, stats))
}

/// Runs `f` when dropped.
fn scopeguard<F: FnOnce()>(f: F) -> impl Drop {
    struct G<F: FnOnce()>(Option<F>);
    impl<F: FnOnce()> Drop for G<F> {
        fn drop(&mut self) {
            if let Some(f) = self.0.take() {
                f()
            }
        }
    }
    G(Some(f))
}

fn thousands(n: u64) -> String {
    let d = n.to_string();
    let mut out = String::new();
    for (i, c) in d.chars().enumerate() {
        if i > 0 && (d.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn print_stats(s: &ReplyStats, max_ctx: Option<u64>, p: &Pal) {
    let mut parts = Vec::new();
    if let Some(n) = s.completion {
        parts.push(format!("{} tokens", thousands(n)));
        if s.gen_secs > 0.0 && !s.stopped {
            parts.push(format!("{}{:.1} tok/s{}{}", p.green, n as f64 / s.gen_secs, p.reset, p.dim));
        }
    }
    if let Some(f) = s.first {
        parts.push(format!("first token {:.1} s", f.as_secs_f64()));
    }
    if let (Some(pr), Some(c), Some(max)) = (s.prompt, s.completion, max_ctx) {
        let used = pr + c;
        parts.push(format!(
            "context {} of {} ({:.0}%)",
            thousands(used),
            thousands(max),
            100.0 * used as f64 / max.max(1) as f64
        ));
    }
    if s.stopped {
        parts.push(format!("{}stopped{}{}", p.yellow, p.reset, p.dim));
    }
    if !parts.is_empty() {
        eprintln!("{}{}{}", p.dim, parts.join(" · "), p.reset);
    }
}

fn help(p: &Pal) {
    let cmds = [
        ("/clear", "start over (forget the conversation)"),
        ("/system TEXT", "set the system prompt and start over (no text removes it)"),
        ("/help", "show this"),
        ("/exit", "quit (also Ctrl+D, or Ctrl+C at the prompt)"),
    ];
    for (c, d) in cmds {
        eprintln!("  {}{c:<14}{} {}{d}{}", p.cyan, p.reset, p.dim, p.reset);
    }
    eprintln!(
        "  {}End a line with \\ to continue on the next one. Ctrl+C stops a reply.{}",
        p.dim, p.reset
    );
}

fn note(p: &Pal, msg: &str) {
    eprintln!("{}{}· {msg}{}", p.dim, p.italic, p.reset);
}

pub fn run(opts: ChatOpts) -> Result<()> {
    let tty_out = std::io::stdout().is_terminal();
    let tty_err = std::io::stderr().is_terminal();
    // Decorations go to stderr, so their colour follows stderr.
    let ui = Ui {
        p: Pal::new(colour_on(tty_err)),
        fancy: tty_out && tty_err && colour_on(tty_out),
    };
    let p = ui.p;
    let tty_in = std::io::stdin().is_terminal();
    install_sigint();

    let agent = crate::hf::chat_agent();
    let https = opts.addr.starts_with("https://");
    let addr = opts
        .addr
        .trim_start_matches("https://")
        .trim_start_matches("http://")
        .trim_end_matches('/')
        .to_string();
    let base = format!("{}://{addr}", if https { "https" } else { "http" });
    let mut _server = None;
    if !healthy(&agent, &base) {
        let (host, port) = addr.rsplit_once(':').ok_or_else(|| anyhow!("--addr must be host:port"))?;
        if !matches!(host, "127.0.0.1" | "localhost") {
            bail!("no ocakd answering at {addr}");
        }
        _server = Some(start_server(&opts, port)?);
        let deadline = Instant::now() + Duration::from_secs(60);
        let mut spin = Spinner::start(&format!("no server at {addr}, starting ocakd"), p, ui.fancy);
        if !ui.fancy {
            eprintln!("no server at {addr}, starting ocakd...");
        }
        while !healthy(&agent, &base) {
            if Instant::now() > deadline {
                spin.stop();
                bail!("ocakd did not come up within 60 s (try running `ocakd --port {port}` to see why)");
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        spin.stop();
    }
    let mut models = list_models(&agent, &base, &opts.api_key)?;
    let mut first = None;
    if models.is_empty() && opts.model.is_none() && tty_in && tty_err {
        first = first_model(&agent, &base, &opts.api_key, &p, ui.fancy, _server.is_some())?;
        models = list_models(&agent, &base, &opts.api_key)?;
    }
    let first = first.filter(|m| models.iter().any(|x| x.id == *m));
    let model = match &opts.model {
        None if first.is_some() => first.unwrap_or_default(),
        Some(m) => models
            .iter()
            .map(|x| &x.id)
            .find(|id| id.as_str() == m)
            .or_else(|| {
                models
                    .iter()
                    .map(|x| &x.id)
                    .find(|id| id.to_lowercase().contains(&m.to_lowercase()))
            })
            .cloned()
            .ok_or_else(|| anyhow!("no model `{m}` on the server"))?,
        None => choose_model(&models, &p)?,
    };
    let max_ctx_of = |models: &[ModelInfo]| models.iter().find(|x| x.id == model).and_then(|x| x.max_ctx);

    // Banner.
    eprintln!();
    eprintln!("{}{}ocak chat{}  {}{model}{}", p.bold, p.magenta, p.reset, p.bold, p.reset);
    let mut facts = vec![addr.clone()];
    if _server.is_some() {
        facts.push("private ocakd, stops when you quit".into());
    }
    if let Some(c) = max_ctx_of(&models) {
        facts.push(format!("context {}", thousands(c)));
    }
    if opts.system.is_some() {
        facts.push("system prompt set".into());
    }
    eprintln!("{}{}{}", p.dim, facts.join(" · "), p.reset);
    eprintln!("{}/help for commands · Ctrl+C stops a reply · Ctrl+D quits{}", p.dim, p.reset);

    let mut system = opts.system.clone();
    let mut history: Vec<Value> = Vec::new();
    let stdin = std::io::stdin();
    let prompt = |cont: bool| {
        if tty_in || tty_err {
            if cont {
                eprint!("{}{}  …{} ", p.dim, p.cyan, p.reset);
            } else {
                eprint!("\n{}{}❯{} ", p.bold, p.cyan, p.reset);
            }
            let _ = std::io::stderr().flush();
        }
    };
    'chat: loop {
        // Read one message; a line ending in `\` continues on the next.
        let mut msg = String::new();
        prompt(false);
        loop {
            let mut line = String::new();
            if stdin.lock().read_line(&mut line)? == 0 {
                if tty_in {
                    eprintln!();
                }
                break 'chat;
            }
            let line = line.trim_end_matches(['\n', '\r']);
            if let Some(head) = line.strip_suffix('\\') {
                msg.push_str(head);
                msg.push('\n');
                prompt(true);
                continue;
            }
            msg.push_str(line);
            break;
        }
        let line = msg.trim();
        match line {
            "" => continue,
            "/exit" | "/quit" => break,
            "/help" | "/?" => {
                help(&p);
                continue;
            }
            "/clear" => {
                history.clear();
                note(&p, "conversation cleared");
                continue;
            }
            _ => {}
        }
        if let Some(s) = line.strip_prefix("/system") {
            system = Some(s.trim().to_string()).filter(|s| !s.is_empty());
            history.clear();
            note(
                &p,
                &format!(
                    "system prompt {}, conversation cleared",
                    if system.is_some() { "set" } else { "removed" }
                ),
            );
            continue;
        }
        if line.starts_with('/') && !line.contains(' ') {
            note(&p, &format!("unknown command {line} (/help lists them)"));
            continue;
        }
        history.push(json!({"role": "user", "content": line}));
        let mut messages = Vec::with_capacity(history.len() + 1);
        if let Some(s) = &system {
            messages.push(json!({"role": "system", "content": s}));
        }
        messages.extend(history.iter().cloned());
        eprintln!();
        match stream_reply(&agent, &base, &opts, &model, &messages, &ui) {
            Ok((reply, stats)) => {
                // The context is known once the model is loaded, which the first reply does.
                if max_ctx_of(&models).is_none() {
                    if let Ok(m) = list_models(&agent, &base, &opts.api_key) {
                        models = m;
                    }
                }
                print_stats(&stats, max_ctx_of(&models), &p);
                if reply.is_empty() && stats.stopped {
                    history.pop();
                } else {
                    history.push(json!({"role": "assistant", "content": reply}));
                }
            }
            Err(e) => {
                eprintln!("{}{}error:{} {e:#}", p.bold, p.red, p.reset);
                history.pop();
            }
        }
    }
    Ok(())
}

/// Model output without terminal control characters (C0 except newline and tab, DEL, C1): a reply cannot move the
/// cursor, set the window title or write the clipboard (OSC 52) through escape sequences.
fn printable(s: &str) -> std::borrow::Cow<'_, str> {
    let bad = |c: char| (c.is_control() && c != '\n' && c != '\t') || ('\u{80}'..='\u{9f}').contains(&c);
    if s.chars().any(bad) {
        s.chars().filter(|&c| !bad(c)).collect::<String>().into()
    } else {
        s.into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feeds the text in pieces of `step` characters, as a stream would, and strips the colour back out.
    fn render(text: &str, step: usize) -> (String, String) {
        let p = Pal::new(true);
        let mut md = Md::new();
        let chars: Vec<char> = text.chars().collect();
        let mut out = String::new();
        for piece in chars.chunks(step) {
            out.push_str(&md.feed(&piece.iter().collect::<String>(), &p));
        }
        out.push_str(&md.finish(&p));
        let mut plain = String::new();
        let mut esc = false;
        for c in out.chars() {
            if esc {
                esc = c != 'm';
            } else if c == '\x1b' {
                esc = true;
            } else {
                plain.push(c);
            }
        }
        (out, plain)
    }

    #[test]
    fn markdown_keeps_the_text_whatever_the_chunking() {
        let text = "# Title\nSome **bold** and `code` here, 2*3=6.\n- item\n  * nested\n1. first\n```rust\nfn main() { let x = a ** b; }\n```\nend **open\nnext line\n";
        for step in [1, 2, 3, 5, 7, 64] {
            let (styled, plain) = render(text, step);
            assert_eq!(plain, text, "step {step}");
            assert!(styled.contains("\x1b[33m\nfn main"), "fence coloured at step {step}");
        }
    }

    #[test]
    fn bold_marker_waits_for_the_next_piece() {
        let p = Pal::new(true);
        let mut md = Md::new();
        let a = md.feed("x *", &p);
        assert_eq!(a, "x ");
        let b = md.feed("*y**", &p);
        assert!(b.contains("\x1b[1m**y**"), "{b:?}");
    }

    #[test]
    fn control_sequences_are_removed() {
        assert_eq!(printable("a\x1b]52;c;ZXZpbA==\x07b\n"), "a]52;c;ZXZpbA==b\n");
        assert_eq!(printable("\u{9b}2J ok"), "2J ok");
    }
}
