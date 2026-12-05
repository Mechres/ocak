//! `ocak chat`: a terminal chat against ocakd (starting a private one when none is running).

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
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

/// A server we started ourselves; killed when the chat ends.
struct Spawned(Child);
impl Drop for Spawned {
    fn drop(&mut self) {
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
    let child = cmd
        .spawn()
        .with_context(|| format!("starting {} (is ocakd installed next to ocak?)", program.display()))?;
    Ok(Spawned(child))
}

fn choose_model(models: &[(String, Option<u64>)]) -> Result<String> {
    match models {
        [] => bail!("the server has no models; get one with `ocak pull owner/repo`"),
        [(m, _)] => Ok(m.clone()),
        _ => {
            if let Some((m, _)) = models.iter().find(|(_, c)| c.is_some()) {
                eprintln!("using the loaded model {m} (pass --model to pick another)");
                return Ok(m.clone());
            }
            eprintln!("Models:");
            for (i, (m, _)) in models.iter().enumerate() {
                eprintln!("  {}. {m}", i + 1);
            }
            loop {
                eprint!("choose [1-{}]: ", models.len());
                let _ = std::io::stderr().flush();
                let mut l = String::new();
                if std::io::stdin().read_line(&mut l)? == 0 {
                    bail!("no model chosen");
                }
                if let Some((m, _)) = l.trim().parse::<usize>().ok().and_then(|n| models.get(n.wrapping_sub(1))) {
                    return Ok(m.clone());
                }
            }
        }
    }
}

/// Streams one reply; returns the visible assistant text.
fn stream_reply(agent: &ureq::Agent, base: &str, opts: &ChatOpts, model: &str, messages: &[Value]) -> Result<String> {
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
    let mut req = agent.post(&format!("{base}/v1/chat/completions"));
    if let Some(k) = &opts.api_key {
        req = req.header("Authorization", &format!("Bearer {k}"));
    }
    let mut resp = req.send_json(&body)?;
    if resp.status().as_u16() != 200 {
        let status = resp.status();
        let text = resp.body_mut().read_to_string().unwrap_or_default();
        let msg = serde_json::from_str::<Value>(&text)
            .ok()
            .and_then(|v| v["error"]["message"].as_str().map(str::to_string))
            .unwrap_or(text);
        bail!("server returned {status}: {msg}");
    }
    let (mut text, mut thinking) = (String::new(), false);
    let (start, mut first, mut usage) = (Instant::now(), None::<Instant>, None::<u64>);
    let mut out = std::io::stdout();
    for line in BufReader::new(resp.body_mut().as_reader()).lines() {
        let line = line?;
        let Some(data) = line.strip_prefix("data:").map(str::trim) else {
            continue;
        };
        if data == "[DONE]" {
            break;
        }
        let Ok(v) = serde_json::from_str::<Value>(data) else { continue };
        if let Some(n) = v["usage"]["completion_tokens"].as_u64() {
            usage = Some(n);
        }
        let delta = &v["choices"][0]["delta"];
        if let Some(r) = delta["reasoning_content"].as_str().filter(|r| !r.is_empty()) {
            first.get_or_insert_with(Instant::now);
            if !thinking {
                write!(out, "\x1b[2m")?;
                thinking = true;
            }
            write!(out, "{}", printable(r))?;
        }
        if let Some(c) = delta["content"].as_str().filter(|c| !c.is_empty()) {
            first.get_or_insert_with(Instant::now);
            if thinking {
                writeln!(out, "\x1b[0m")?;
                thinking = false;
            }
            write!(out, "{}", printable(c))?;
            text.push_str(c);
        }
        out.flush()?;
    }
    if thinking {
        write!(out, "\x1b[0m")?;
    }
    writeln!(out)?;
    if let (Some(n), Some(f)) = (usage, first) {
        let secs = f.elapsed().as_secs_f64().max(1e-3);
        eprintln!(
            "\x1b[2m[{n} tokens, {:.1} tok/s, first token after {:.1}s]\x1b[0m",
            n as f64 / secs,
            (f - start).as_secs_f64()
        );
    }
    Ok(text)
}

pub fn run(opts: ChatOpts) -> Result<()> {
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
        eprintln!("no server at {addr}, starting ocakd...");
        _server = Some(start_server(&opts, port)?);
        let deadline = Instant::now() + Duration::from_secs(60);
        while !healthy(&agent, &base) {
            if Instant::now() > deadline {
                bail!("ocakd did not come up within 60 s (try running `ocakd --port {port}` to see why)");
            }
            std::thread::sleep(Duration::from_millis(250));
        }
    }
    let mut listing = get(&agent, &base, "/v1/models", &opts.api_key)?;
    if listing.status().as_u16() == 401 {
        bail!("the server wants an API key (--api-key or OCAK_API_KEY)");
    }
    let v: Value = listing.body_mut().read_json()?;
    let models: Vec<(String, Option<u64>)> = v["data"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|m| Some((m["id"].as_str()?.to_string(), m["ocak"]["max_ctx"].as_u64())))
                .collect()
        })
        .unwrap_or_default();
    let model = match &opts.model {
        Some(m) => models
            .iter()
            .map(|(id, _)| id)
            .find(|id| id.as_str() == m)
            .or_else(|| {
                models
                    .iter()
                    .map(|(id, _)| id)
                    .find(|id| id.to_lowercase().contains(&m.to_lowercase()))
            })
            .cloned()
            .ok_or_else(|| anyhow!("no model `{m}` on the server"))?,
        None => choose_model(&models)?,
    };
    eprintln!("chatting with {model}   (/exit to quit, /clear to restart, /system TEXT to set a system prompt)");
    let mut system = opts.system.clone();
    let mut history: Vec<Value> = Vec::new();
    let stdin = std::io::stdin();
    loop {
        eprint!("\n\x1b[1m>\x1b[0m ");
        let _ = std::io::stderr().flush();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let line = line.trim();
        match line {
            "" => continue,
            "/exit" | "/quit" => break,
            "/clear" => {
                history.clear();
                eprintln!("(history cleared)");
                continue;
            }
            _ => {}
        }
        if let Some(s) = line.strip_prefix("/system") {
            system = Some(s.trim().to_string()).filter(|s| !s.is_empty());
            history.clear();
            eprintln!(
                "(system prompt {}, history cleared)",
                if system.is_some() { "set" } else { "removed" }
            );
            continue;
        }
        history.push(json!({"role": "user", "content": line}));
        let mut messages = Vec::with_capacity(history.len() + 1);
        if let Some(s) = &system {
            messages.push(json!({"role": "system", "content": s}));
        }
        messages.extend(history.iter().cloned());
        match stream_reply(&agent, &base, &opts, &model, &messages) {
            Ok(reply) => history.push(json!({"role": "assistant", "content": reply})),
            Err(e) => {
                eprintln!("error: {e:#}");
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
