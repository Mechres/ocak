//! `ocak connect <tool>`: point a coding agent (Claude Code, OpenCode, Pi) at ocakd by writing its config file.
//!
//! Every write keeps a one-time backup of the file as it was before Ocak first touched it (`<file>.ocak-backup`),
//! only adds or updates Ocak's own entries, and `--remove` takes them out again. `--dry-run` prints the result instead.

use anyhow::{bail, Context, Result};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::time::Duration;

#[derive(Clone, Copy, PartialEq, Eq, Debug, clap::ValueEnum)]
pub enum Tool {
    /// Claude Code (Anthropic Messages API)
    Claude,
    /// OpenCode (OpenAI-compatible provider)
    Opencode,
    /// Pi coding agent (OpenAI-compatible provider)
    Pi,
    /// OpenAI Codex CLI (not supported yet: it needs the Responses API)
    Codex,
    /// Any other OpenAI-compatible client: print the base URL and environment variables
    Openai,
}

pub struct ConnectOpts {
    pub tool: Tool,
    pub addr: String,
    pub model: Option<String>,
    pub api_key: Option<String>,
    pub context: Option<u64>,
    pub global: bool,
    pub dry_run: bool,
    pub remove: bool,
    pub models_dir: PathBuf,
}

/// Context assumed for models that are not loaded yet (the loaded model reports the context it is served with).
const DEFAULT_CONTEXT: u64 = 32768;
/// Placeholder key when ocakd runs without `--api-key` (it accepts any key then).
const NO_KEY: &str = "ocak";

#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    pub id: String,
    /// Served context: only the model ocakd has loaded reports one.
    pub max_ctx: Option<u64>,
}

/// Architectures that are not chat models (speech recognition, embeddings, projectors).
fn is_chat(id: &str, arch: &str) -> bool {
    let lower = id.to_ascii_lowercase();
    !matches!(
        arch,
        "dflash" | "qwen3a" | "whisper" | "parakeet" | "cohere_v2" | "clip" | "bert" | "nomic-bert" | "jina-bert-v2" | "t5encoder"
    ) && !lower.contains("dflash")
        && !lower.starts_with("mtp-")
        && !lower.contains("embed")
        && !ocak_gguf::catalog::is_speech_model(id, arch)
}

fn base_url(addr: &str) -> String {
    let a = addr.trim().trim_end_matches('/');
    if a.starts_with("http://") || a.starts_with("https://") {
        a.to_string()
    } else {
        format!("http://{a}")
    }
}

/// `Ok(None)` when no server answers at `base`.
fn server_models(base: &str, key: &Option<String>) -> Result<Option<Vec<Model>>> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(3)))
        .http_status_as_error(false)
        .build()
        .into();
    let mut req = agent.get(format!("{base}/v1/models"));
    if let Some(k) = key {
        req = req.header("Authorization", format!("Bearer {k}"));
    }
    let Ok(mut resp) = req.call() else {
        return Ok(None);
    };
    if resp.status().as_u16() == 401 {
        bail!("ocakd at {base} wants an API key: pass --api-key (or set OCAK_API_KEY)");
    }
    if !resp.status().is_success() {
        bail!("ocakd at {base} answered /v1/models with HTTP {}", resp.status());
    }
    let v: Value = resp.body_mut().read_json().context("reading /v1/models")?;
    let models = v["data"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|m| {
                    let id = m["id"].as_str()?;
                    is_chat(id, m["ocak"]["arch"].as_str().unwrap_or("")).then(|| Model {
                        id: id.to_string(),
                        max_ctx: m["ocak"]["max_ctx"].as_u64(),
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    Ok(Some(models))
}

fn local_models(dir: &Path) -> Vec<Model> {
    ocak_gguf::catalog::scan(&[dir.to_path_buf()])
        .into_iter()
        .filter(|e| !e.is_mmproj && is_chat(&e.id, &e.arch))
        .map(|e| Model { id: e.id, max_ctx: None })
        .collect()
}

/// The model the user asked for (exact id, else a unique case-insensitive substring), else the loaded one, else the
/// only one. `Ok(None)` when it is ambiguous and nothing was asked for.
pub fn pick<'a>(models: &'a [Model], want: Option<&str>) -> Result<Option<&'a Model>> {
    if let Some(w) = want {
        if let Some(m) = models.iter().find(|m| m.id.eq_ignore_ascii_case(w)) {
            return Ok(Some(m));
        }
        let wl = w.to_ascii_lowercase();
        let hits: Vec<&Model> = models.iter().filter(|m| m.id.to_ascii_lowercase().contains(&wl)).collect();
        return match hits.as_slice() {
            [m] => Ok(Some(m)),
            [] => bail!("no model matches '{w}'. Available: {}", list(models)),
            _ => bail!(
                "'{w}' matches several models: {}",
                hits.iter().map(|m| m.id.as_str()).collect::<Vec<_>>().join(", ")
            ),
        };
    }
    if let Some(m) = models.iter().find(|m| m.max_ctx.is_some()) {
        return Ok(Some(m));
    }
    Ok(match models {
        [m] => Some(m),
        _ => None,
    })
}

fn list(models: &[Model]) -> String {
    if models.is_empty() {
        "(none)".into()
    } else {
        models.iter().map(|m| m.id.as_str()).collect::<Vec<_>>().join(", ")
    }
}

fn ctx_of(m: &Model, fallback: u64) -> u64 {
    m.max_ctx.unwrap_or(fallback)
}

fn obj(v: &mut Value) -> &mut Map<String, Value> {
    if !v.is_object() {
        *v = Value::Object(Map::new());
    }
    v.as_object_mut().unwrap()
}

/// `v[key]` as an object, created (or replaced when it is not an object).
fn child<'a>(v: &'a mut Value, key: &str) -> &'a mut Value {
    let m = obj(v);
    let e = m.entry(key.to_string()).or_insert_with(|| Value::Object(Map::new()));
    if !e.is_object() {
        *e = Value::Object(Map::new());
    }
    e
}

// ---- Claude Code: settings.json "env" ----

const CLAUDE_KEYS: [&str; 8] = [
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_MODEL",
    "ANTHROPIC_DEFAULT_OPUS_MODEL",
    "ANTHROPIC_DEFAULT_SONNET_MODEL",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL",
    "API_TIMEOUT_MS",
    "CLAUDE_CODE_MAX_CONTEXT_TOKENS",
];

/// Routes Claude Code to ocakd: every model alias (and background tasks, which use the Haiku alias) maps to `model`,
/// the request timeout allows for long prompt evaluation on a local GPU, and Claude Code compacts at `ctx`, the
/// context ocakd serves (it assumes 1M tokens for a model id it does not know).
pub fn claude_apply(settings: &mut Value, base: &str, key: &str, model: &str, ctx: u64) {
    let env = obj(child(settings, "env"));
    let set = |env: &mut Map<String, Value>, k: &str, v: &str| {
        env.insert(k.to_string(), Value::String(v.to_string()));
    };
    set(env, "ANTHROPIC_BASE_URL", base);
    // A bearer token, not ANTHROPIC_API_KEY: Claude Code asks the user to approve a custom API key.
    set(env, "ANTHROPIC_AUTH_TOKEN", key);
    for k in [
        "ANTHROPIC_MODEL",
        "ANTHROPIC_DEFAULT_OPUS_MODEL",
        "ANTHROPIC_DEFAULT_SONNET_MODEL",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL",
    ] {
        set(env, k, model);
    }
    set(env, "API_TIMEOUT_MS", "1800000");
    set(env, "CLAUDE_CODE_MAX_CONTEXT_TOKENS", &ctx.to_string());
}

/// Removes what `claude_apply` wrote, only when `ANTHROPIC_BASE_URL` still points at `base` (so a gateway the user
/// configured later is left alone). Returns whether anything changed.
pub fn claude_remove(settings: &mut Value, base: &str) -> bool {
    let Some(env) = settings.get_mut("env").and_then(Value::as_object_mut) else {
        return false;
    };
    if env.get("ANTHROPIC_BASE_URL").and_then(Value::as_str) != Some(base) {
        return false;
    }
    for k in CLAUDE_KEYS {
        env.remove(k);
    }
    if env.is_empty() {
        settings.as_object_mut().unwrap().remove("env");
    }
    true
}

// ---- OpenCode: opencode.json "provider.ocak" ----

/// Adds (or refreshes) an `ocak` provider. Models already listed keep their settings; `default` also makes one of
/// them OpenCode's default model.
pub fn opencode_apply(cfg: &mut Value, base: &str, key: &str, models: &[(String, u64)], default: Option<&str>) {
    if cfg.get("$schema").is_none() {
        obj(cfg).insert("$schema".into(), json!("https://opencode.ai/config.json"));
    }
    let p = child(child(cfg, "provider"), "ocak");
    let pm = obj(p);
    pm.entry("npm").or_insert(json!("@ai-sdk/openai-compatible"));
    pm.entry("name").or_insert(json!("Ocak"));
    let opts = obj(child(p, "options"));
    opts.insert("baseURL".into(), json!(format!("{base}/v1")));
    opts.insert("apiKey".into(), json!(key));
    let list = obj(child(p, "models"));
    for (id, ctx) in models {
        list.entry(id.clone()).or_insert_with(|| {
            json!({
                "name": id,
                "tool_call": true,
                "limit": { "context": ctx, "output": (*ctx / 4).clamp(1024, 16384) }
            })
        });
    }
    if let Some(d) = default {
        obj(cfg).insert("model".into(), json!(format!("ocak/{d}")));
    }
}

pub fn opencode_remove(cfg: &mut Value) -> bool {
    let mut changed = false;
    if let Some(p) = cfg.get_mut("provider").and_then(Value::as_object_mut) {
        changed |= p.remove("ocak").is_some();
        if p.is_empty() {
            cfg.as_object_mut().unwrap().remove("provider");
        }
    }
    if cfg.get("model").and_then(Value::as_str).is_some_and(|m| m.starts_with("ocak/")) {
        cfg.as_object_mut().unwrap().remove("model");
        changed = true;
    }
    changed
}

// ---- Pi: <agent-dir>/models.json "providers.ocak" ----

/// Adds (or refreshes) an `ocak` provider. Model entries already there (with tuned sampling, say) are kept as they are.
pub fn pi_apply(cfg: &mut Value, base: &str, key: &str, models: &[(String, u64)]) {
    if cfg.get("$schema").is_none() {
        obj(cfg).insert("$schema".into(), json!("https://pi.dev/schemas/models.schema.json"));
    }
    let p = child(child(cfg, "providers"), "ocak");
    let pm = obj(p);
    pm.entry("name").or_insert(json!("Ocak"));
    pm.insert("baseUrl".into(), json!(format!("{base}/v1")));
    pm.entry("api").or_insert(json!("openai-completions"));
    pm.insert("apiKey".into(), json!(key));
    pm.entry("compat").or_insert(json!({
        "supportsStore": false,
        "supportsDeveloperRole": false,
        "supportsReasoningEffort": false,
        "supportsUsageInStreaming": true,
        "supportsStrictMode": false,
        "maxTokensField": "max_tokens",
        "thinkingFormat": "qwen-chat-template"
    }));
    let list = pm.entry("models").or_insert_with(|| json!([]));
    if !list.is_array() {
        *list = json!([]);
    }
    let arr = list.as_array_mut().unwrap();
    for (id, ctx) in models {
        if arr.iter().any(|m| m["id"].as_str() == Some(id)) {
            continue;
        }
        arr.push(json!({
            "id": id,
            "name": id,
            "reasoning": true,
            "contextWindow": ctx,
            "maxTokens": (*ctx / 4).clamp(1024, 16384),
            "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 }
        }));
    }
}

pub fn pi_remove(cfg: &mut Value) -> bool {
    let Some(p) = cfg.get_mut("providers").and_then(Value::as_object_mut) else {
        return false;
    };
    p.remove("ocak").is_some()
}

// ---- files ----

fn home() -> Result<PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .filter(|h| !h.is_empty())
        .map(PathBuf::from)
        .context("cannot find the home directory (HOME / USERPROFILE)")
}

fn claude_path(global: bool) -> Result<PathBuf> {
    Ok(if global {
        home()?.join(".claude").join("settings.json")
    } else {
        std::env::current_dir()?.join(".claude").join("settings.local.json")
    })
}

fn opencode_path() -> Result<PathBuf> {
    let dir = match std::env::var_os("XDG_CONFIG_HOME").filter(|d| !d.is_empty()) {
        Some(d) => PathBuf::from(d).join("opencode"),
        None => home()?.join(".config").join("opencode"),
    };
    let json = dir.join("opencode.json");
    let jsonc = dir.join("opencode.jsonc");
    // Prefer the plain JSON file; a .jsonc one is used only when it is the only file (comments are not kept).
    Ok(if !json.exists() && jsonc.exists() { jsonc } else { json })
}

fn pi_path() -> Result<PathBuf> {
    let dir = match std::env::var_os("PI_CODING_AGENT_DIR").filter(|d| !d.is_empty()) {
        Some(d) => PathBuf::from(d),
        None => home()?.join(".pi").join("agent"),
    };
    Ok(dir.join("models.json"))
}

/// The file's JSON (an empty object when it does not exist or is empty).
fn read_json(path: &Path) -> Result<Value> {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(json!({})),
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
    };
    if text.trim().is_empty() {
        return Ok(json!({}));
    }
    let v: Value = serde_json::from_str(&text).with_context(|| {
        format!(
            "{} is not plain JSON (comments or trailing commas?); edit it by hand or run with --dry-run to see the entries",
            path.display()
        )
    })?;
    if !v.is_object() {
        bail!("{} does not hold a JSON object", path.display());
    }
    Ok(v)
}

fn backup_path(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".ocak-backup");
    path.with_file_name(name)
}

/// Writes `v` to `path` (through a temporary file, so a crash never leaves half a config). The first time Ocak changes
/// an existing file it keeps the original next to it.
fn write_json(path: &Path, v: &Value, dry_run: bool) -> Result<()> {
    let text = serde_json::to_string_pretty(v)? + "\n";
    if dry_run {
        println!("--- {} (dry run, not written) ---\n{text}", path.display());
        return Ok(());
    }
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    if path.exists() {
        let bak = backup_path(path);
        if !bak.exists() {
            std::fs::copy(path, &bak).with_context(|| format!("backing up {}", path.display()))?;
            println!("Backed up the original to {}", bak.display());
        }
    }
    replace_file(path, &text)
}

fn replace_file(path: &Path, text: &str) -> Result<()> {
    let mut tmp = path.as_os_str().to_os_string();
    tmp.push(".ocak-tmp");
    let tmp = PathBuf::from(tmp);
    std::fs::write(&tmp, text).with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

/// Writes the config with Ocak's entries taken out (no new backup: this restores). A file left empty is deleted, since
/// only Ocak had anything in it.
fn write_removed(path: &Path, v: &Value, dry_run: bool) -> Result<()> {
    let empty = v.as_object().is_some_and(|m| m.is_empty());
    if dry_run {
        if empty {
            println!("--- {} would be deleted (dry run) ---", path.display());
        } else {
            println!(
                "--- {} (dry run, not written) ---\n{}",
                path.display(),
                serde_json::to_string_pretty(v)?
            );
        }
        return Ok(());
    }
    if empty {
        std::fs::remove_file(path).with_context(|| format!("deleting {}", path.display()))?;
        return Ok(());
    }
    replace_file(path, &(serde_json::to_string_pretty(v)? + "\n"))
}

// ---- command ----

pub fn run(o: ConnectOpts) -> Result<()> {
    let base = base_url(&o.addr);
    let key = o.api_key.clone().unwrap_or_else(|| NO_KEY.to_string());
    match o.tool {
        Tool::Codex => {
            println!(
                "Codex CLI is not supported yet: it only talks the OpenAI Responses API (`wire_api = \"responses\"`), and \
                 ocakd serves Chat Completions and Anthropic Messages.\nClients that work today: claude, opencode, pi \
                 (`ocak connect --help`), or any OpenAI-compatible client (`ocak connect openai`)."
            );
            return Ok(());
        }
        Tool::Openai => {
            println!("Base URL: {base}/v1\nAPI key:  {key}\n\nFor clients that read the standard variables:");
            println!("  export OPENAI_BASE_URL={base}/v1\n  export OPENAI_API_KEY={key}");
            println!("\nModel ids are the GGUF file names without .gguf (`curl {base}/v1/models` lists them).");
            return Ok(());
        }
        _ => {}
    }

    if o.remove {
        let (path, changed) = match o.tool {
            Tool::Claude => {
                let path = claude_path(o.global)?;
                let mut v = read_json(&path)?;
                let changed = claude_remove(&mut v, &base);
                if changed {
                    write_removed(&path, &v, o.dry_run)?;
                }
                (path, changed)
            }
            Tool::Opencode => {
                let path = opencode_path()?;
                let mut v = read_json(&path)?;
                let changed = opencode_remove(&mut v);
                if changed {
                    write_removed(&path, &v, o.dry_run)?;
                }
                (path, changed)
            }
            Tool::Pi => {
                let path = pi_path()?;
                let mut v = read_json(&path)?;
                let changed = pi_remove(&mut v);
                if changed {
                    write_removed(&path, &v, o.dry_run)?;
                }
                (path, changed)
            }
            Tool::Codex | Tool::Openai => unreachable!(),
        };
        if changed {
            println!("Removed the Ocak entries from {}", path.display());
        } else {
            println!("No Ocak entries to remove in {}", path.display());
        }
        return Ok(());
    }

    let (models, server_up) = match server_models(&base, &o.api_key)? {
        Some(m) => (m, true),
        None => (local_models(&o.models_dir), false),
    };
    if models.is_empty() {
        bail!(
            "no chat models found ({}). Get one with `ocak pull unsloth/Qwen3-4B-GGUF`",
            if server_up {
                format!("ocakd at {base}")
            } else {
                o.models_dir.display().to_string()
            }
        );
    }
    if !server_up {
        println!(
            "Note: no ocakd answers at {base}; using the models in {}. Start the server before using the agent.",
            o.models_dir.display()
        );
    }
    let fallback = o.context.unwrap_or(DEFAULT_CONTEXT);
    let picked = pick(&models, o.model.as_deref())?;

    match o.tool {
        Tool::Claude => {
            let Some(m) = picked else {
                bail!("several models are available; choose one with --model: {}", list(&models));
            };
            let ctx = o.context.unwrap_or(ctx_of(m, fallback));
            let path = claude_path(o.global)?;
            let mut v = read_json(&path)?;
            claude_apply(&mut v, &base, &key, &m.id, ctx);
            write_json(&path, &v, o.dry_run)?;
            if !o.dry_run {
                println!("Claude Code now uses {} through ocakd ({}).", m.id, path.display());
            }
            if o.global {
                println!("This applies to every Claude Code session on this computer. Undo with `ocak connect claude --global --remove`.");
            } else {
                println!(
                    "This applies to Claude Code started in {} (a personal, uncommitted settings file). Use --global for \
                     every project; undo with `ocak connect claude --remove`.",
                    std::env::current_dir()?.display()
                );
            }
            if m.max_ctx.is_none() && o.context.is_none() {
                println!(
                    "Claude Code will compact at {ctx} tokens. {} is not loaded, so that is a guess: if ocakd serves it with \
                     a smaller context, rerun this command once it is loaded (or pass --context).",
                    m.id
                );
            }
            if ctx < 32768 {
                println!(
                    "Claude Code sends a long system prompt and many tool definitions: start ocakd with --max-ctx 32768 or \
                     more (this model is served with {ctx} tokens)."
                );
            }
        }
        Tool::Opencode | Tool::Pi => {
            let entries: Vec<(String, u64)> = models.iter().map(|m| (m.id.clone(), ctx_of(m, fallback))).collect();
            let path = if o.tool == Tool::Opencode { opencode_path()? } else { pi_path()? };
            let mut v = read_json(&path)?;
            if o.tool == Tool::Opencode {
                // Change the user's default model only when one was asked for.
                let default = o.model.as_ref().and(picked).map(|m| m.id.as_str());
                opencode_apply(&mut v, &base, &key, &entries, default);
            } else {
                pi_apply(&mut v, &base, &key, &entries);
            }
            write_json(&path, &v, o.dry_run)?;
            let name = if o.tool == Tool::Opencode { "OpenCode" } else { "Pi" };
            if !o.dry_run {
                println!(
                    "Added the `ocak` provider with {} model(s) to {} ({}).",
                    entries.len(),
                    name,
                    path.display()
                );
            }
            match (o.tool, picked) {
                (Tool::Opencode, Some(m)) if o.model.is_some() => println!("Default model: ocak/{}", m.id),
                (Tool::Opencode, _) => println!("Pick a model with /models in OpenCode, or rerun with --model to make one the default."),
                _ => println!("Pick a model with /model in Pi (provider `ocak`)."),
            }
            println!(
                "Models that are not loaded yet are listed with a {fallback}-token context (--context to change); undo \
                 with `ocak connect {} --remove`.",
                if o.tool == Tool::Opencode { "opencode" } else { "pi" }
            );
        }
        Tool::Codex | Tool::Openai => unreachable!(),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(id: &str, ctx: Option<u64>) -> Model {
        Model {
            id: id.into(),
            max_ctx: ctx,
        }
    }

    #[test]
    fn base_url_adds_scheme_and_trims() {
        assert_eq!(base_url("127.0.0.1:8090"), "http://127.0.0.1:8090");
        assert_eq!(base_url("http://box:8090/"), "http://box:8090");
        assert_eq!(base_url(" https://x.example "), "https://x.example");
    }

    #[test]
    fn chat_filter_drops_companions_and_non_chat_models() {
        assert!(is_chat("Qwen3-4B-Q4_K_M", "qwen3"));
        assert!(!is_chat("Qwen3-ASR-1.7B-Q8_0", "qwen3a"));
        assert!(!is_chat("dflash-Muse-Glimmer", "dflash"));
        assert!(!is_chat("LFM3-1.7B-DFlash2-Q4_0", ""));
        assert!(!is_chat("nomic-embed-text-v1.5", "nomic-bert"));
        assert!(is_chat("RVN-IQ2_S-mtp", "qwen35"));
    }

    #[test]
    fn pick_prefers_exact_then_substring_then_loaded_then_only() {
        let ms = vec![
            m("Qwen3-4B-Q4_K_M", None),
            m("Qwen3-30B-A3B-Q4_K_M", Some(16384)),
            m("gemma-4-12b", None),
        ];
        assert_eq!(pick(&ms, Some("gemma")).unwrap().unwrap().id, "gemma-4-12b");
        assert_eq!(pick(&ms, Some("qwen3-4b-q4_k_m")).unwrap().unwrap().id, "Qwen3-4B-Q4_K_M");
        assert!(pick(&ms, Some("Qwen3")).is_err(), "ambiguous substring");
        assert!(pick(&ms, Some("llama")).is_err(), "no match");
        assert_eq!(pick(&ms, None).unwrap().unwrap().id, "Qwen3-30B-A3B-Q4_K_M", "the loaded model");
        let unloaded = vec![m("a", None), m("b", None)];
        assert!(pick(&unloaded, None).unwrap().is_none());
        assert_eq!(pick(&unloaded[..1], None).unwrap().unwrap().id, "a");
    }

    #[test]
    fn claude_apply_keeps_other_settings_and_remove_restores_them() {
        let mut s = json!({"model": "opus", "env": {"FOO": "1"}, "permissions": {"allow": ["Bash(ls)"]}});
        let before = s.clone();
        claude_apply(&mut s, "http://127.0.0.1:8090", "ocak", "Qwen3-4B", 32768);
        assert_eq!(s["env"]["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "32768");
        assert_eq!(s["env"]["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8090");
        assert_eq!(s["env"]["ANTHROPIC_DEFAULT_HAIKU_MODEL"], "Qwen3-4B");
        assert_eq!(s["env"]["FOO"], "1");
        assert_eq!(s["permissions"], before["permissions"]);
        assert!(s["env"].get("ANTHROPIC_API_KEY").is_none());
        // A different gateway configured later is not removed.
        assert!(!claude_remove(&mut s.clone(), "http://other:1"));
        assert!(claude_remove(&mut s, "http://127.0.0.1:8090"));
        assert_eq!(s, before);
        // An env block that only held Ocak's entries goes away entirely.
        let mut fresh = json!({});
        claude_apply(&mut fresh, "http://h:1", "k", "m", 8192);
        assert!(claude_remove(&mut fresh, "http://h:1"));
        assert_eq!(fresh, json!({}));
    }

    #[test]
    fn opencode_apply_adds_provider_without_touching_existing_entries() {
        let mut c = json!({
            "$schema": "https://opencode.ai/config.json",
            "provider": {"ollama": {"npm": "@ai-sdk/openai-compatible", "options": {"baseURL": "http://127.0.0.1:8089"}}},
            "model": "ollama/gemma",
            "mcp": {"x": {"type": "local"}}
        });
        let before = c.clone();
        let models = vec![("Qwen3-4B".to_string(), 32768), ("gemma-4-12b".to_string(), 9216)];
        opencode_apply(&mut c, "http://127.0.0.1:8090", "ocak", &models, None);
        assert_eq!(c["provider"]["ocak"]["options"]["baseURL"], "http://127.0.0.1:8090/v1");
        assert_eq!(c["provider"]["ocak"]["models"]["gemma-4-12b"]["limit"]["context"], 9216);
        assert_eq!(c["provider"]["ocak"]["models"]["Qwen3-4B"]["limit"]["output"], 8192);
        assert_eq!(c["model"], "ollama/gemma", "default model unchanged without --model");
        assert_eq!(c["provider"]["ollama"], before["provider"]["ollama"]);
        // A user's edit to an Ocak model survives a second run; a new model is added; --model sets the default.
        c["provider"]["ocak"]["models"]["Qwen3-4B"]["name"] = json!("my name");
        let more = vec![("Qwen3-4B".to_string(), 32768), ("new".to_string(), 4096)];
        opencode_apply(&mut c, "http://127.0.0.1:8090", "ocak", &more, Some("new"));
        assert_eq!(c["provider"]["ocak"]["models"]["Qwen3-4B"]["name"], "my name");
        assert_eq!(c["provider"]["ocak"]["models"]["new"]["limit"]["output"], 1024);
        assert_eq!(c["model"], "ocak/new");
        assert!(opencode_remove(&mut c));
        let mut expect = before.clone();
        expect.as_object_mut().unwrap().remove("model");
        assert_eq!(c, expect, "remove drops the provider and an ocak/ default model");
        assert!(!opencode_remove(&mut c));
    }

    #[test]
    fn pi_apply_keeps_tuned_models_and_adds_missing_ones() {
        let mut c = json!({"providers": {"ocak": {
            "name": "Ocak", "baseUrl": "http://127.0.0.1:9999/v1", "api": "openai-completions", "apiKey": "old",
            "compat": {"thinkingFormat": "qwen-chat-template"},
            "models": [{"id": "Qwen3-4B", "samplingParams": {"temperature": 0.6}, "contextWindow": 32768}]
        }, "other": {"name": "Other"}}});
        let models = vec![("Qwen3-4B".to_string(), 16384), ("RVN".to_string(), 65536)];
        pi_apply(&mut c, "http://127.0.0.1:8090", "ocak", &models);
        let p = &c["providers"]["ocak"];
        assert_eq!(p["baseUrl"], "http://127.0.0.1:8090/v1");
        assert_eq!(p["apiKey"], "ocak");
        assert_eq!(p["compat"], json!({"thinkingFormat": "qwen-chat-template"}), "existing compat kept");
        assert_eq!(p["models"].as_array().unwrap().len(), 2);
        assert_eq!(p["models"][0]["samplingParams"]["temperature"], 0.6, "tuned entry untouched");
        assert_eq!(p["models"][0]["contextWindow"], 32768);
        assert_eq!(p["models"][1]["id"], "RVN");
        assert_eq!(p["models"][1]["maxTokens"], 16384);
        assert_eq!(c["providers"]["other"]["name"], "Other");
        assert!(pi_remove(&mut c));
        assert!(c["providers"].get("ocak").is_none());
        assert_eq!(c["providers"]["other"]["name"], "Other");
    }

    #[test]
    fn write_json_backs_up_the_original_once() {
        let dir = std::env::temp_dir().join(format!("ocak-connect-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("sub").join("settings.json");
        write_json(&path, &json!({"a": 1}), false).unwrap();
        assert!(!backup_path(&path).exists(), "nothing to back up for a new file");
        write_json(&path, &json!({"a": 2}), false).unwrap();
        write_json(&path, &json!({"a": 3}), false).unwrap();
        assert_eq!(
            read_json(&backup_path(&path)).unwrap(),
            json!({"a": 1}),
            "the backup is the pre-Ocak file"
        );
        assert_eq!(read_json(&path).unwrap(), json!({"a": 3}));
        write_removed(&path, &json!({"b": 1}), false).unwrap();
        assert_eq!(read_json(&path).unwrap(), json!({"b": 1}));
        write_removed(&path, &json!({}), false).unwrap();
        assert!(!path.exists(), "a config only Ocak used is deleted");
        std::fs::write(&path, "{ // comment\n}").unwrap();
        assert!(read_json(&path).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
