//! `ocak top`: a live terminal dashboard of a running ocakd, drawn with plain ANSI escapes.
//!
//! It polls `/v1/ocak/status`, keeps a short history (GPU load, request throughput) and redraws in the
//! terminal's alternate screen without clearing it first, so the picture does not flicker. `NO_COLOR` or
//! output that is not a terminal turns colours off.
use serde_json::Value;
use std::collections::VecDeque;
use std::fmt::Write as _;
use std::io::{IsTerminal, Write};
use std::time::{Duration, Instant};

const POLL: Duration = Duration::from_millis(750);
const HISTORY: usize = 120;
const GIB: f64 = (1u64 << 30) as f64;
const MIB: f64 = (1u64 << 20) as f64;

pub struct TopOpts {
    pub addr: String,
    pub api_key: Option<String>,
}

/// Colours, or empty strings when they are off.
struct Pal {
    reset: &'static str,
    bold: &'static str,
    dim: &'static str,
    red: &'static str,
    green: &'static str,
    yellow: &'static str,
    blue: &'static str,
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
                red: "\x1b[31m",
                green: "\x1b[32m",
                yellow: "\x1b[33m",
                blue: "\x1b[34m",
                cyan: "\x1b[36m",
                magenta: "\x1b[35m",
            }
        } else {
            Pal {
                reset: "",
                bold: "",
                dim: "",
                red: "",
                green: "",
                yellow: "",
                blue: "",
                cyan: "",
                magenta: "",
            }
        }
    }

    /// Green for a low share, yellow from 70 %, red from 90 % (for "how full" figures).
    fn load(&self, frac: f64) -> &'static str {
        if frac >= 0.9 {
            self.red
        } else if frac >= 0.7 {
            self.yellow
        } else {
            self.green
        }
    }

    /// The reverse of `load`, for "how good" figures such as a cache hit rate.
    fn good(&self, frac: f64) -> &'static str {
        if frac >= 0.9 {
            self.green
        } else if frac >= 0.6 {
            self.yellow
        } else {
            self.red
        }
    }
}

/// Last finished request as seen from the poll loop.
struct LastRun {
    tokens: u64,
    secs: Option<f64>,
    at: Instant,
}

#[derive(Default)]
struct History {
    busy: VecDeque<f64>,
    prev_tokens: Option<u64>,
    /// When the engine was first seen generating, for the wall-clock rate of the request that follows.
    busy_since: Option<Instant>,
    last_run: Option<LastRun>,
    /// Expert-cache fill bytes and generated tokens at the last idle snapshot, for the traffic per token.
    prev_fill: Option<(u64, u64)>,
    fill_per_tok: Option<f64>,
    /// Rolling hit-rate history for sparklines (KV radix & MoE expert cache).
    radix_hit: VecDeque<f64>,
    expert_hit: VecDeque<f64>,
}

impl History {
    fn update(&mut self, v: &Value, now: Instant) {
        if let Some(b) = v["gpu"]["gpu_busy_percent"].as_f64() {
            if self.busy.len() == HISTORY {
                self.busy.pop_front();
            }
            self.busy.push_back(b / 100.0);
        }
        let generating = v["active"]["generating"].as_bool() == Some(true);
        let toks = v["tokens_generated_total"].as_u64().unwrap_or(0);
        // A request already running at the first poll started at an unknown time: give it no rate.
        if generating && self.busy_since.is_none() && self.prev_tokens.is_some() {
            self.busy_since = Some(now);
        }
        // The counter moves when a request finishes; the time since the engine went busy is its wall time.
        if let Some(p) = self.prev_tokens {
            if toks > p {
                self.last_run = Some(LastRun {
                    tokens: toks - p,
                    secs: self.busy_since.map(|s| now.duration_since(s).as_secs_f64().max(POLL.as_secs_f64())),
                    at: now,
                });
                self.busy_since = if generating { Some(now) } else { None };
            }
        }
        if !generating && self.busy_since.is_some_and(|s| now.duration_since(s) > POLL * 2) && self.prev_tokens == Some(toks) {
            // Busy without producing tokens (load, an aborted request): forget the start.
            self.busy_since = None;
        }
        self.prev_tokens = Some(toks);

        let c = &v["active"]["expert_cache"];
        if let Some(f) = c["fill_bytes"].as_u64() {
            let (eh, em) = (c["hits"].as_u64().unwrap_or(0), c["misses"].as_u64().unwrap_or(0));
            if eh + em > 0 {
                if self.expert_hit.len() == HISTORY {
                    self.expert_hit.pop_front();
                }
                self.expert_hit.push_back(eh as f64 / (eh + em) as f64);
            }
            // While generating, the cache figures are the last idle snapshot: compare only idle ones.
            if !generating {
                if let Some((pf, pt)) = self.prev_fill {
                    if toks > pt && f >= pf {
                        self.fill_per_tok = Some((f - pf) as f64 / (toks - pt) as f64);
                    }
                }
                if self.prev_fill.is_none_or(|(_, pt)| toks != pt) {
                    self.prev_fill = Some((f, toks));
                }
            }
        }
        let rh = v["kv_radix_hits_total"].as_u64().unwrap_or(0);
        let pt = v["prompt_tokens_total"].as_u64().unwrap_or(0);
        if pt > 0 {
            if self.radix_hit.len() == HISTORY {
                self.radix_hit.pop_front();
            }
            self.radix_hit.push_back((rh as f64 / pt as f64).clamp(0.0, 1.0));
        }
    }
}

#[cfg(unix)]
pub(crate) fn term_size() -> (usize, usize) {
    // SAFETY: TIOCGWINSZ fills a plain struct; a failed call leaves it zeroed.
    let mut ws: libc::winsize = unsafe { std::mem::zeroed() };
    let ok = unsafe { libc::ioctl(libc::STDOUT_FILENO, libc::TIOCGWINSZ, &mut ws) } == 0;
    if ok && ws.ws_col > 0 && ws.ws_row > 0 {
        (ws.ws_col as usize, ws.ws_row as usize)
    } else {
        (100, 40)
    }
}

/// Without a size query here, `COLUMNS` / `LINES` when the shell exports them, else a common size.
#[cfg(not(unix))]
pub(crate) fn term_size() -> (usize, usize) {
    let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).filter(|&n| n > 0).unwrap_or(d);
    (env("COLUMNS", 100), env("LINES", 40))
}

fn bar(frac: f64, width: usize, color: &str, p: &Pal) -> String {
    let frac = if frac.is_finite() { frac.clamp(0.0, 1.0) } else { 0.0 };
    // Eighth blocks give the bar a smooth end.
    const PART: [&str; 8] = ["", "▏", "▎", "▍", "▌", "▋", "▊", "▉"];
    let eighths = (frac * width as f64 * 8.0).round() as usize;
    let (full, part) = (eighths / 8, eighths % 8);
    let mut s = String::new();
    s.push_str(color);
    s.push_str(&"█".repeat(full.min(width)));
    let mut used = full.min(width);
    if used < width && part > 0 {
        s.push_str(PART[part]);
        used += 1;
    }
    s.push_str(p.reset);
    s.push_str(p.dim);
    s.push_str(&"·".repeat(width - used));
    s.push_str(p.reset);
    s
}

fn sparkline(vals: &VecDeque<f64>, width: usize) -> String {
    const TICKS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    let skip = vals.len().saturating_sub(width);
    let mut s = String::new();
    for v in vals.iter().skip(skip) {
        s.push(TICKS[((v.clamp(0.0, 1.0) * 7.0).round()) as usize]);
    }
    s
}

/// 1234567 -> "1,234,567".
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

fn size(bytes: f64) -> String {
    if bytes >= GIB {
        format!("{:.1} GiB", bytes / GIB)
    } else {
        format!("{:.0} MiB", bytes / MIB)
    }
}

fn ago(d: Duration) -> String {
    let s = d.as_secs();
    match s {
        0..=4 => "just now".into(),
        5..=59 => format!("{s} s ago"),
        60..=3599 => format!("{} min ago", s / 60),
        _ => format!("{} h ago", s / 3600),
    }
}

/// Characters a string takes on screen, ignoring ANSI escapes.
fn visible_len(s: &str) -> usize {
    let mut n = 0;
    let mut esc = false;
    for c in s.chars() {
        if esc {
            esc = c != 'm';
        } else if c == '\x1b' {
            esc = true;
        } else {
            n += 1;
        }
    }
    n
}

fn trunc(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let mut t: String = s.chars().take(max.saturating_sub(1)).collect();
        t.push('…');
        t
    }
}

/// `─ Title ─────` across the width.
fn section(out: &mut String, title: &str, extra: &str, w: usize, p: &Pal) {
    let head = format!("─ {}{title}{}{} ", p.bold, p.reset, extra);
    let fill = w.saturating_sub(visible_len(&head));
    let _ = writeln!(out, "{}{head}{}{}{}", p.blue, p.blue, "─".repeat(fill), p.reset);
}

fn residency(state: &str, p: &Pal) -> (String, u8) {
    match state {
        "active_gpu" => (format!("{}● on GPU{}", p.green, p.reset), 0),
        "co_resident" => (format!("{}● co-resident{}", p.green, p.reset), 1),
        "loading" => (format!("{}◐ loading{}", p.yellow, p.reset), 2),
        "warm_sleep" => (format!("{}◌ asleep (RAM){}", p.cyan, p.reset), 3),
        _ => (format!("{}○ on disk{}", p.dim, p.reset), 4),
    }
}

fn render(out: &mut String, addr: &str, v: &Value, h: &History, now: Instant, w: usize, rows: usize, p: &Pal) {
    let bw = w.saturating_sub(64).clamp(12, 40); // bar width
    let a = v.get("active").filter(|a| !a.is_null());
    let generating = a.is_some_and(|a| a["generating"].as_bool() == Some(true));

    // Title line.
    let state = if generating {
        format!("{}{}● generating{}", p.bold, p.green, p.reset)
    } else if a.is_some() {
        format!("{}● idle{}", p.dim, p.reset)
    } else {
        format!("{}○ no model loaded{}", p.dim, p.reset)
    };
    let left = format!(" {}{}ocak top{} {}{addr}{}", p.bold, p.magenta, p.reset, p.dim, p.reset);
    let gap = w.saturating_sub(visible_len(&left) + visible_len(&state) + 1);
    let _ = writeln!(out, "{left}{}{state}", " ".repeat(gap));
    out.push('\n');

    // GPU.
    let dev = v["gpu_devices"]
        .as_array()
        .and_then(|d| d.iter().find(|x| x["selected"].as_bool() == Some(true)).or_else(|| d.first()))
        .and_then(|d| d["name"].as_str())
        .map(|n| format!(" {}· {n}{}", p.dim, p.reset))
        .unwrap_or_default();
    section(out, "GPU", &dev, w, p);
    if let Some(g) = v.get("gpu").filter(|g| g.is_object()) {
        let f = |k: &str| g[k].as_f64().unwrap_or(0.0);
        let v_tot = f("vram_total_bytes");
        let g_tot = f("gtt_total_bytes");
        let is_apu = v_tot > 0.0 && v_tot <= (2u64 << 30) as f64 && g_tot > v_tot;
        let bars: Vec<(&str, f64, f64)> = if is_apu {
            let mut rows = vec![("APU ", f("vram_used_bytes") + f("gtt_used_bytes"), v_tot + g_tot)];
            if let Some(hm) = v.get("host_memory").filter(|h| h.is_object()) {
                let ht = hm["total_bytes"].as_f64().unwrap_or(0.0);
                let ha = hm["available_bytes"].as_f64().unwrap_or(0.0);
                if ht > 0.0 {
                    rows.push(("RAM ", (ht - ha).max(0.0), ht));
                }
            }
            rows
        } else {
            vec![
                ("VRAM", f("vram_used_bytes"), v_tot),
                ("GTT ", f("gtt_used_bytes"), g_tot),
            ]
        };
        for (label, used, total) in bars {
            let frac = used / total.max(1.0);
            let _ = writeln!(
                out,
                "  {label}  {}  {}{:>3.0}%{}  {} of {}",
                bar(frac, bw, p.load(frac), p),
                p.bold,
                frac * 100.0,
                p.reset,
                size(used),
                size(total),
            );
        }
        let busy = f("gpu_busy_percent") / 100.0;
        let spark_w = w.saturating_sub(bw + 31).clamp(8, 48);
        let _ = writeln!(
            out,
            "  Load  {}  {}{:>3.0}%{}  {}{}{} {}← last {} s{}",
            bar(busy, bw, p.load(busy), p),
            p.bold,
            busy * 100.0,
            p.reset,
            p.cyan,
            sparkline(&h.busy, spark_w),
            p.reset,
            p.dim,
            (h.busy.len().min(spark_w) as f64 * POLL.as_secs_f64()).round(),
            p.reset
        );
        let temp = f("temp_celsius");
        let tc = if temp >= 85.0 {
            p.red
        } else if temp >= 70.0 {
            p.yellow
        } else {
            p.green
        };
        let _ = writeln!(
            out,
            "        Power {}{:.0} W{}   Temperature {tc}{temp:.0} °C{}",
            p.bold,
            f("power_watts"),
            p.reset,
            p.reset
        );
    } else {
        let _ = writeln!(
            out,
            "  {}No live GPU readings (they come from the amdgpu driver).{}",
            p.dim, p.reset
        );
    }

    // Host.
    let total = v["host_memory"]["total_bytes"].as_f64().unwrap_or(0.0);
    let avail = v["host_memory"]["available_bytes"].as_f64().unwrap_or(0.0);
    let cpu = &v["cpu"];
    let feats: Vec<&str> = [("avx2", "AVX2"), ("fma", "FMA"), ("f16c", "F16C")]
        .iter()
        .filter(|(k, _)| cpu[*k].as_bool() == Some(true))
        .map(|(_, n)| *n)
        .collect();
    section(out, "Host", "", w, p);
    if total > 0.0 {
        let used = total - avail;
        let frac = used / total;
        let _ = writeln!(
            out,
            "  RAM   {}  {}{:>3.0}%{}  {} of {}",
            bar(frac, bw, p.load(frac), p),
            p.bold,
            frac * 100.0,
            p.reset,
            size(used),
            size(total)
        );
    }
    let hip = if v["hip"]["available"].as_bool() == Some(true) {
        format!("{}available{}", p.green, p.reset)
    } else {
        format!("{}not found{}", p.dim, p.reset)
    };
    let _ = writeln!(
        out,
        "        CPU {} threads{}   HIP {hip}",
        cpu["logical_cpus"].as_u64().unwrap_or(0),
        if feats.is_empty() {
            String::new()
        } else {
            format!(" ({})", feats.join(" "))
        },
    );

    // Activity.
    section(out, "Activity", "", w, p);
    let last = match &h.last_run {
        Some(r) => {
            let rate = r.secs.map_or(String::new(), |s| {
                format!(" in {s:.1} s  ≈ {}{}{:.1} tok/s{}", p.bold, p.green, r.tokens as f64 / s, p.reset)
            });
            format!(
                "{} tokens{rate}  {}({}){}",
                thousands(r.tokens),
                p.dim,
                ago(now.duration_since(r.at)),
                p.reset
            )
        }
        None if generating => format!("{}in progress…{}", p.yellow, p.reset),
        None => format!("{}none since ocak top started{}", p.dim, p.reset),
    };
    let _ = writeln!(out, "  Last request    {last}");
    let _ = writeln!(
        out,
        "  Since start     {}{}{} tokens out · {}{}{} requests · {}{}{} prompt tokens from cache",
        p.bold,
        thousands(v["tokens_generated_total"].as_u64().unwrap_or(0)),
        p.reset,
        p.bold,
        thousands(v["requests_total"].as_u64().unwrap_or(0)),
        p.reset,
        p.bold,
        thousands(v["kv_radix_hits_total"].as_u64().unwrap_or(0)),
        p.reset,
    );
    if h.last_run.as_ref().is_some_and(|r| r.secs.is_some()) {
        let _ = writeln!(
            out,
            "  {}(rate is wall clock per request, prompt processing included){}",
            p.dim, p.reset
        );
    }

    // Active model.
    if let Some(a) = a {
        let id = a["id"].as_str().unwrap_or("");
        section(out, "Loaded", &format!(" {}· {}{}", p.cyan, id, p.reset), w, p);
        let est = a["estimated_vram_bytes"].as_f64().unwrap_or(0.0);
        let _ = writeln!(
            out,
            "  Backend {}{}{}   KV cache {}{}{}{}",
            p.bold,
            a["backend"].as_str().unwrap_or("?"),
            p.reset,
            p.bold,
            a["kv_format"].as_str().unwrap_or("?"),
            p.reset,
            if est > 0.0 {
                format!("   needs ≈{} VRAM", size(est))
            } else {
                String::new()
            }
        );
        let cap = a["kv_capacity"].as_u64().unwrap_or(0);
        let max = a["max_ctx"].as_u64().unwrap_or(0);
        let frac = cap as f64 / max.max(1) as f64;
        let _ = writeln!(
            out,
            "  Context  {}  {} of {} tokens reserved {}(grows on demand){}",
            bar(frac, bw, p.blue, p),
            thousands(cap),
            thousands(max),
            p.dim,
            p.reset
        );
        if let Some(c) = a.get("expert_cache").filter(|c| !c.is_null()) {
            let (hits, miss, fill) = (
                c["hits"].as_u64().unwrap_or(0),
                c["misses"].as_u64().unwrap_or(0),
                c["fill_bytes"].as_f64().unwrap_or(0.0),
            );
            let frac = hits as f64 / (hits + miss).max(1) as f64;
            let spark = if !h.expert_hit.is_empty() {
                format!("  {}{}{}", p.cyan, sparkline(&h.expert_hit, 16), p.reset)
            } else {
                String::new()
            };
            let _ = writeln!(
                out,
                "  Experts  {}  {}{:.1}%{} hit in VRAM · {} pulled from RAM{}{}",
                bar(frac, bw, p.good(frac), p),
                p.bold,
                frac * 100.0,
                p.reset,
                size(fill),
                h.fill_per_tok.map_or(String::new(), |b| format!(" · {:.1} MiB/tok", b / MIB)),
                spark,
            );
        }
        let rh = v["kv_radix_hits_total"].as_u64().unwrap_or(0);
        let pt = v["prompt_tokens_total"].as_u64().unwrap_or(0);
        if pt > 0 {
            let frac = (rh as f64 / pt as f64).clamp(0.0, 1.0);
            let spark = if !h.radix_hit.is_empty() {
                format!("  {}{}{}", p.cyan, sparkline(&h.radix_hit, 16), p.reset)
            } else {
                String::new()
            };
            let _ = writeln!(
                out,
                "  KV radix {}  {}{:.1}%{} hit · {} / {} prompt tok{}",
                bar(frac, bw, p.good(frac), p),
                p.bold,
                frac * 100.0,
                p.reset,
                thousands(rh),
                thousands(pt),
                spark,
            );
        }
        let allocs = a["pager_allocs"].as_u64().unwrap_or(0);
        if allocs > 0 {
            let _ = writeln!(
                out,
                "  KV pages {} in use · {} hits · {} misses · {} evictions",
                thousands(a["kv_pages"].as_u64().unwrap_or(0)),
                thousands(a["pager_hits"].as_u64().unwrap_or(0)),
                thousands(a["pager_misses"].as_u64().unwrap_or(0)),
                thousands(a["pager_evictions"].as_u64().unwrap_or(0)),
            );
        }
        if generating {
            let _ = writeln!(
                out,
                "  {}(engine busy: these figures are from before this request){}",
                p.dim, p.reset
            );
        }
    }

    // Models.
    let mut models: Vec<&Value> = v["models"]
        .as_array()
        .map(|m| m.iter().filter(|m| m["is_mmproj"].as_bool() != Some(true)).collect())
        .unwrap_or_default();
    models.sort_by_key(|m| {
        (
            residency(m["residency"].as_str().unwrap_or(""), p).1,
            m["id"].as_str().unwrap_or("").to_string(),
        )
    });
    let loaded = models
        .iter()
        .filter(|m| residency(m["residency"].as_str().unwrap_or(""), p).1 < 4)
        .count();
    section(
        out,
        "Models",
        &format!(" {}· {loaded} in memory, {} on disk{}", p.dim, models.len(), p.reset),
        w,
        p,
    );
    // The engine column only says something when models differ in it.
    let engine = |m: &Value| m["engine"].as_str().unwrap_or("").to_string();
    let show_engine = models.windows(2).any(|x| engine(x[0]) != engine(x[1]));
    let fixed = 2 + 16 + 2 + 12 + 8 + 8 + 2 + if show_engine { 15 } else { 0 };
    let show_inputs = w >= fixed + 17 + 30;
    let idw = w.saturating_sub(fixed + if show_inputs { 17 } else { 0 }).clamp(16, 52);
    let _ = writeln!(
        out,
        "  {}{:<16}{:<idw$}  {:<12}{:<8}{:>8}  {}{}{}",
        p.dim,
        "STATE",
        "MODEL",
        "ARCH",
        "QUANT",
        "SIZE",
        if show_engine { format!("{:<15}", "ENGINE") } else { String::new() },
        if show_inputs { "INPUTS" } else { "" },
        p.reset
    );
    let used_rows = out.lines().count() + 2;
    let room = rows.saturating_sub(used_rows).max(3);
    let shown = if models.len() > room { room - 1 } else { models.len() };
    for m in models.iter().take(shown) {
        let (st, _) = residency(m["residency"].as_str().unwrap_or(""), p);
        let pad = 16usize.saturating_sub(visible_len(&st));
        let inputs: Vec<&str> = m["modalities"]
            .as_array()
            .map(|x| x.iter().filter_map(|s| s.as_str()).collect())
            .unwrap_or_default();
        let _ = writeln!(
            out,
            "  {st}{}{:<idw$}  {:<12}{:<8}{:>8}  {}{}{}{}",
            " ".repeat(pad),
            trunc(m["id"].as_str().unwrap_or(""), idw),
            trunc(m["arch"].as_str().unwrap_or(""), 11),
            trunc(m["quant"].as_str().unwrap_or(""), 7),
            size(m["size_bytes"].as_f64().unwrap_or(0.0)),
            if show_engine {
                format!("{:<15}", trunc(&engine(m), 14))
            } else {
                String::new()
            },
            p.dim,
            if show_inputs { inputs.join(" ") } else { String::new() },
            p.reset,
        );
    }
    if shown < models.len() {
        let _ = writeln!(
            out,
            "  {}… {} more (enlarge the terminal to see them){}",
            p.dim,
            models.len() - shown,
            p.reset
        );
    }
    let sleep = v["sleep_idle_seconds"].as_u64().unwrap_or(0);
    let _ = writeln!(
        out,
        "\n {}Ctrl+C to quit · idle models sleep after {} · updated every {} ms{}",
        p.dim,
        if sleep == 0 { "never".to_string() } else { format!("{sleep} s") },
        POLL.as_millis(),
        p.reset
    );
}

/// Writes a frame over the previous one: each line clears its own tail, then everything below is cleared.
fn present(frame: &str, w: usize) -> std::io::Result<()> {
    let mut s = String::with_capacity(frame.len() + 256);
    s.push_str("\x1b[H");
    for line in frame.lines() {
        // Long lines would wrap and push the frame down; cut them at the terminal width.
        if visible_len(line) > w {
            let mut n = 0;
            let mut esc = false;
            for c in line.chars() {
                if esc {
                    esc = c != 'm';
                } else if c == '\x1b' {
                    esc = true;
                } else {
                    if n == w {
                        continue;
                    }
                    n += 1;
                }
                s.push(c);
            }
        } else {
            s.push_str(line);
        }
        s.push_str("\x1b[0m\x1b[K\r\n");
    }
    s.push_str("\x1b[J");
    let mut out = std::io::stdout().lock();
    out.write_all(s.as_bytes())?;
    out.flush()
}

pub async fn run(opts: TopOpts) -> anyhow::Result<()> {
    let clean = opts.addr.trim_start_matches("http://").trim_end_matches('/').to_string();
    let auth = opts.api_key.filter(|k| !k.is_empty()).map(|k| format!("Bearer {k}"));
    let headers: Vec<(&str, &str)> = auth.as_deref().map(|a| vec![("Authorization", a)]).unwrap_or_default();
    let tty = std::io::stdout().is_terminal();
    let p = Pal::new(tty && std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty()));
    let mut hist = History::default();
    const SPIN: [char; 4] = ['◐', '◓', '◑', '◒'];
    let mut tick = 0usize;

    if tty {
        // Alternate screen, hidden cursor.
        print!("\x1b[?1049h\x1b[?25l");
    }
    let res: anyhow::Result<()> = async {
        loop {
            let (w, rows) = term_size();
            let w = w.min(140);
            let mut frame = String::new();
            let now = Instant::now();
            match ocak_federation::bridges::http_request_with_headers(
                &clean,
                "GET",
                "/v1/ocak/status",
                "application/json",
                &[],
                &headers,
            )
            .await
            {
                Ok((200, body)) => match serde_json::from_slice::<Value>(&body) {
                    Ok(v) => {
                        hist.update(&v, now);
                        render(&mut frame, &clean, &v, &hist, now, w, rows, &p);
                    }
                    Err(e) => {
                        let _ = writeln!(frame, " {}ocak top{}  {clean}\n\n  Unreadable status reply: {e}", p.bold, p.reset);
                    }
                },
                Ok((401, _)) | Ok((403, _)) => {
                    let _ = writeln!(
                        frame,
                        " {}ocak top{}  {clean}\n\n  {}ocakd refused the request (HTTP 401/403).{} Pass --api-key or set OCAK_API_KEY.",
                        p.bold, p.reset, p.red, p.reset
                    );
                }
                Ok((c, _)) => {
                    let _ = writeln!(frame, " {}ocak top{}  {clean}\n\n  {}HTTP {c}{} from ocakd.", p.bold, p.reset, p.red, p.reset);
                }
                Err(e) => {
                    let _ = writeln!(
                        frame,
                        " {}ocak top{}  {clean}\n\n  {}{} Waiting for ocakd…{}\n  {}{e}{}\n\n  Start it with {}ocakd{} or point at another one with {}--addr host:port{}.",
                        p.bold, p.reset, p.yellow, SPIN[tick % 4], p.reset, p.dim, p.reset, p.bold, p.reset, p.bold, p.reset
                    );
                }
            }
            tick += 1;
            if tty {
                present(&frame, w)?;
            } else {
                println!("{frame}");
                std::io::stdout().flush()?;
            }
            tokio::select! {
                _ = tokio::time::sleep(POLL) => {}
                _ = tokio::signal::ctrl_c() => break,
            }
        }
        Ok(())
    }
    .await;
    if tty {
        print!("\x1b[?25h\x1b[?1049l");
        let _ = std::io::stdout().flush();
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helpers() {
        assert_eq!(thousands(0), "0");
        assert_eq!(thousands(1234567), "1,234,567");
        assert_eq!(visible_len("\x1b[1mab\x1b[0mc"), 3);
        assert_eq!(trunc("abcdef", 4), "abc…");
        let p = Pal::new(false);
        assert_eq!(visible_len(&bar(0.5, 10, "", &p)), 10);
        assert_eq!(visible_len(&bar(1.5, 10, "", &p)), 10);
        assert_eq!(sparkline(&VecDeque::from(vec![0.0, 1.0, 0.5]), 2), "█▅");
    }
}
