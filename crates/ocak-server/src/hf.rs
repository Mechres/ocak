//! Hugging Face model downloads for the web UI's Download page: search GGUF repositories, list a repository's GGUF
//! files, and download them into the first models directory (one folder per repository, so a vision projector sits
//! next to its model) with resume (`.part` files), a SHA-256 check against the published LFS digest, progress and
//! cancel. A finished download rescans the catalog, so the model shows up without a restart.
//!
//! The server talks to huggingface.co only for these requests. Gated or private repositories need a token:
//! `HF_TOKEN` (or `HUGGING_FACE_HUB_TOKEN`), else `~/.cache/huggingface/token` (what `huggingface-cli login` writes).
use crate::state::AppState;
use serde_json::{json, Value};
use std::io::{Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const HF: &str = "https://huggingface.co";
/// A download that receives nothing for this long is given up (it resumes from the `.part` file).
const STALL: Duration = Duration::from_secs(60);

fn agent(timeout: Option<Duration>) -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(15)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        .timeout_global(timeout)
        .user_agent("ocak")
        .build()
        .new_agent()
}

fn token() -> Option<String> {
    for k in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        if let Ok(t) = std::env::var(k) {
            if !t.trim().is_empty() {
                return Some(t.trim().to_string());
            }
        }
    }
    let home = std::env::var_os("HOME")?;
    let t = std::fs::read_to_string(Path::new(&home).join(".cache/huggingface/token")).ok()?;
    let t = t.trim();
    (!t.is_empty() && t.len() < 512).then(|| t.to_string())
}

fn get(url: &str, timeout: Option<Duration>) -> Result<ureq::http::Response<ureq::Body>, String> {
    let mut r = agent(timeout).get(url);
    if let Some(t) = token() {
        r = r.header("Authorization", &format!("Bearer {t}"));
    }
    r.call().map_err(|e| match e {
        ureq::Error::StatusCode(401 | 403) => {
            "this repository is gated or private: accept its terms on huggingface.co and start ocakd with HF_TOKEN set".into()
        }
        ureq::Error::StatusCode(404) => "not found on Hugging Face".into(),
        ureq::Error::StatusCode(429) => "Hugging Face rate limit reached: wait a minute and try again".into(),
        e => format!("Hugging Face request failed: {e}"),
    })
}

/// `owner/name` with the characters Hugging Face allows.
pub(crate) fn valid_repo(repo: &str) -> bool {
    let ok = |s: &str| {
        !s.is_empty() && s.len() <= 96 && s.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c)) && !s.starts_with('.')
    };
    matches!(repo.split_once('/'), Some((o, n)) if ok(o) && ok(n))
}

fn enc(s: &str) -> String {
    s.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => (b as char).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

/// Download address of a file in a repository.
pub fn file_url(repo: &str, path: &str) -> String {
    format!(
        "{HF}/{repo}/resolve/main/{}",
        path.split('/').map(enc).collect::<Vec<_>>().join("/")
    )
}

/// GGUF repositories matching `q` (all GGUF repositories when empty), most downloaded first by default.
pub(crate) fn search(q: &str, sort: &str) -> Result<Value, String> {
    let sort = match sort {
        "likes" | "lastModified" | "trendingScore" | "createdAt" => sort,
        _ => "downloads",
    };
    let url = format!(
        "{HF}/api/models?filter=gguf&sort={sort}&direction=-1&limit=40&search={}",
        enc(q.trim())
    );
    let mut resp = get(&url, Some(Duration::from_secs(20)))?;
    let v: Value = resp.body_mut().read_json().map_err(|e| e.to_string())?;
    let items: Vec<Value> = v
        .as_array()
        .map(|a| a.as_slice())
        .unwrap_or(&[])
        .iter()
        .filter(|m| m.get("private").and_then(|p| p.as_bool()) != Some(true))
        .map(|m| {
            let tags: Vec<&str> = m
                .get("tags")
                .and_then(|t| t.as_array())
                .map_or(Vec::new(), |t| t.iter().filter_map(|x| x.as_str()).collect());
            let vision = tags.iter().any(|t| matches!(*t, "image-text-to-text" | "vision" | "multimodal"));
            let audio = tags
                .iter()
                .any(|t| matches!(*t, "audio-text-to-text" | "automatic-speech-recognition" | "any-to-any"));
            json!({
                "id": m.get("id"),
                "downloads": m.get("downloads"),
                "likes": m.get("likes"),
                "created": m.get("createdAt"),
                "gated": m.get("gated").is_some_and(|g| g != &Value::Bool(false)),
                "vision": vision,
                "audio": audio,
            })
        })
        .collect();
    Ok(json!({ "models": items }))
}

/// `split` index and count of a `name-00001-of-00003.gguf` part.
fn split_part(name: &str) -> Option<(u32, u32)> {
    let stem = name.strip_suffix(".gguf")?;
    let (rest, total) = stem.rsplit_once("-of-")?;
    let (_, idx) = rest.rsplit_once('-')?;
    Some((idx.parse().ok()?, total.parse().ok()?))
}

/// The quantization named in a GGUF file name (`Q4_K_M`, `IQ2_XXS`, `UD-Q4_K_XL`, `BF16`...).
fn quant_of(name: &str) -> String {
    let stem = name.trim_end_matches(".gguf");
    let stem = match split_part(name) {
        Some(_) => stem
            .rsplit_once("-of-")
            .map_or(stem, |(r, _)| r.rsplit_once('-').map_or(r, |(a, _)| a)),
        None => stem,
    };
    let up = stem.to_ascii_uppercase();
    // Find the token that starts a quant name, then take it with its suffixes (Q4_K_M -> "Q4", "K", "M").
    let parts: Vec<&str> = up.split(['-', '.']).collect();
    for (i, p) in parts.iter().enumerate().rev() {
        let first = p.split('_').next().unwrap_or("");
        let is_q = (first.starts_with('Q') || first.starts_with("IQ") || first.starts_with("TQ"))
            && first
                .trim_start_matches(['I', 'T', 'Q'])
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_digit());
        if is_q || matches!(first, "F16" | "BF16" | "F32" | "FP16" | "MXFP4") {
            let ud = i > 0 && parts[i - 1] == "UD";
            return if ud { format!("UD-{p}") } else { p.to_string() };
        }
    }
    String::new()
}

/// Where a repository's files go: `<first models dir>/<owner>_<name>`.
fn repo_dir(st: &AppState, repo: &str) -> Option<PathBuf> {
    let base = st.cfg.models_dirs.first()?;
    Some(base.join(repo.replace('/', "_")))
}

/// Projectors are saved with the model's name in theirs (`mmproj-F16.gguf` -> `mmproj-<repo name>-F16.gguf`), so the
/// catalog does not fill with identical `mmproj-F16` entries.
fn dest_name(repo: &str, path: &str) -> String {
    let base = path.rsplit('/').next().unwrap_or(path).to_string();
    let model = repo
        .split('/')
        .nth(1)
        .unwrap_or(repo)
        .trim_end_matches("-GGUF")
        .trim_end_matches("-gguf");
    match base.strip_prefix("mmproj") {
        Some(rest) if !base.to_lowercase().contains(&model.to_lowercase()) => format!("mmproj-{model}{rest}"),
        _ => base,
    }
}

/// Where `name`, the file `path` of the repository, is saved below `dir`.
fn dest_path(dir: &Path, path: &str, name: &str) -> PathBuf {
    match ocak_gguf::catalog::kept_folder(path) {
        Some(sub) => dir.join(sub).join(name),
        None => dir.join(name),
    }
}

/// A file name that is safe to create in the models directory on every platform: no separators or drive prefixes
/// (`\evil.gguf`, `C:\evil.gguf`), no control characters, not `.` / `..` or hidden, and not a Windows device name.
fn safe_file_name(name: &str) -> bool {
    if name.is_empty()
        || name.len() > 200
        || name.starts_with('.')
        || name.ends_with([' ', '.'])
        || name
            .chars()
            .any(|c| c.is_control() || matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|'))
    {
        return false;
    }
    let stem = name.split('.').next().unwrap_or(name).to_ascii_uppercase();
    !matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        && !((stem.starts_with("COM") || stem.starts_with("LPT")) && stem.len() == 4 && stem.as_bytes()[3].is_ascii_digit())
}

/// The GGUF files of a repository: name, size, quant, kind (`model`, `mmproj`, `audio`, `speech`, `dflash`, `split`), already on disk or not.
pub(crate) fn files(st: &AppState, repo: &str) -> Result<Value, String> {
    if !valid_repo(repo) {
        return Err("invalid repository name".into());
    }
    let tree = tree(repo)?;
    let dir = repo_dir(st, repo);
    let mut out = Vec::new();
    let mut seen_groups: Vec<(String, String, u32)> = Vec::new();
    for (path, size, _) in &tree {
        let name = path.rsplit('/').next().unwrap_or(path);
        if let Some((prefix, _, count)) = ocak_gguf::split_name(Path::new(name)) {
            // A split model is one entry, offered through its first part; the download takes every part.
            let key = (path.rsplit_once('/').map_or("", |(d, _)| d).to_string(), prefix.clone(), count);
            if seen_groups.contains(&key) {
                continue;
            }
            seen_groups.push(key);
            let Some(parts) = split_group(&tree, path) else {
                // Parts missing from the listing: nothing to download.
                out.push(json!({ "path": null, "name": format!("{prefix} (incomplete: {count} parts expected)"), "size": size, "quant": quant_of(name), "kind": "split", "downloaded": false }));
                continue;
            };
            let on_disk = dir.as_ref().is_some_and(|d| {
                parts
                    .iter()
                    .all(|(p, sz, _)| std::fs::metadata(d.join(dest_name(repo, p))).ok().is_some_and(|m| m.len() == *sz))
            });
            out.push(json!({
                "path": parts[0].0, "name": format!("{prefix} ({count} parts)"), "size": parts.iter().map(|p| p.1).sum::<u64>(),
                "quant": quant_of(name), "kind": "model", "parts": count, "downloaded": on_disk,
            }));
            continue;
        }
        let lower = name.to_lowercase();
        let kind = if let Some(k) = ocak_gguf::catalog::companion_folder(path) {
            k
        } else if lower.starts_with("mmproj") {
            "mmproj"
        } else if lower.contains("dflash") || lower.contains("-dspark") {
            "dflash"
        } else {
            "model"
        };
        let dest = dir.as_ref().map(|d| dest_path(d, path, &dest_name(repo, path)));
        let on_disk = dest
            .as_ref()
            .and_then(|d| std::fs::metadata(d).ok())
            .is_some_and(|m| m.len() == *size);
        out.push(json!({ "path": path, "name": name, "size": size, "quant": quant_of(name), "kind": kind, "downloaded": on_disk }));
    }
    Ok(json!({ "repo": repo, "files": out, "dir": dir.map(|d| d.display().to_string()) }))
}

/// The parts (path, size, sha256), in order, of the split model that `path` is a part of: `None` when the listing
/// lacks one of them.
fn split_group(tree: &[(String, u64, Option<String>)], path: &str) -> Option<Vec<(String, u64, Option<String>)>> {
    let dir = path.rsplit_once('/').map_or("", |(d, _)| d);
    let (prefix, _, count) = ocak_gguf::split_name(Path::new(path.rsplit('/').next()?))?;
    let name = |i: u32| format!("{prefix}-{i:05}-of-{count:05}.gguf");
    (1..=count)
        .map(|i| {
            let full = if dir.is_empty() { name(i) } else { format!("{dir}/{}", name(i)) };
            tree.iter().find(|t| t.0 == full).cloned()
        })
        .collect()
}

/// (path, size, sha256) of every GGUF file of a repository.
fn tree(repo: &str) -> Result<Vec<(String, u64, Option<String>)>, String> {
    let mut resp = get(
        &format!("{HF}/api/models/{repo}/tree/main?recursive=true"),
        Some(Duration::from_secs(30)),
    )?;
    let v: Value = resp.body_mut().read_json().map_err(|e| e.to_string())?;
    Ok(v.as_array()
        .map(|a| a.as_slice())
        .unwrap_or(&[])
        .iter()
        .filter(|f| f.get("type").and_then(|t| t.as_str()) == Some("file"))
        .filter_map(|f| {
            let path = f.get("path")?.as_str()?.to_string();
            if !path.to_lowercase().ends_with(".gguf") || path.contains("..") || path.starts_with('/') {
                return None;
            }
            let size = f.pointer("/lfs/size").or_else(|| f.get("size"))?.as_u64()?;
            let sha = f
                .pointer("/lfs/oid")
                .and_then(|o| o.as_str())
                .filter(|o| o.len() == 64)
                .map(str::to_string);
            Some((path, size, sha))
        })
        .collect())
}

#[derive(Clone)]
struct JobFile {
    path: String,
    name: String,
    size: u64,
    sha256: Option<String>,
    dest: PathBuf,
}

#[derive(Clone, PartialEq)]
enum JobState {
    Queued,
    Running,
    Verifying,
    Done,
    Failed(String),
    Cancelled,
    /// Was queued or running when the server stopped; resuming continues from the partial files.
    Interrupted,
}

pub(crate) struct Job {
    id: u64,
    repo: String,
    files: Vec<JobFile>,
    total: u64,
    done: AtomicU64,
    speed: AtomicU64,
    state: Mutex<JobState>,
    cancel: AtomicBool,
    current: Mutex<String>,
}

#[derive(Default)]
pub(crate) struct Downloads {
    jobs: Mutex<Vec<Arc<Job>>>,
    next: AtomicU64,
    /// One download at a time: the others wait here.
    slot: Mutex<()>,
    /// Model headers read for `fit`, newest last: (repository, file and its digest) -> header.
    headers: Mutex<Vec<(String, Arc<ocak_gguf::GgufFile>)>>,
}

/// Headers kept in memory (a parsed tokenizer takes tens of MB).
const HEADER_CACHE: usize = 3;

/// The file name without its quantization, to tell quantizations of one model from different models in a repository.
fn model_stem(path: &str) -> String {
    let name = path.rsplit('/').next().unwrap_or(path);
    let stem = match ocak_gguf::split_name(Path::new(name)) {
        Some((prefix, _, _)) => prefix,
        None => name.trim_end_matches(".gguf").to_string(),
    };
    let up = stem.to_ascii_uppercase();
    match quant_of(name) {
        q if q.is_empty() => up,
        q => up.replace(&q, "").trim_matches(['-', '.', '_']).to_string(),
    }
}

/// Reads the header of a model from Hugging Face, all its parts, without the weights.
fn header(parts: &[(String, u64, Option<String>)], repo: &str) -> Result<ocak_gguf::GgufFile, String> {
    let mut out = Vec::new();
    for (path, size, _) in parts {
        let url = file_url(repo, path);
        let mut resp = get(&url, Some(Duration::from_secs(60)))?;
        let name = path.rsplit('/').next().unwrap_or(path);
        // Dropping the response closes the connection: only the header is transferred.
        out.push(ocak_gguf::read_header(name, *size, &mut resp.body_mut().as_reader()).map_err(|e| format!("{name}: {e}"))?);
    }
    ocak_gguf::GgufFile::from_headers(out).map_err(|e| e.to_string())
}

/// `header`, read once per file version.
fn cached_header(st: &AppState, repo: &str, parts: &[(String, u64, Option<String>)]) -> Result<Arc<ocak_gguf::GgufFile>, String> {
    let key = format!("{repo}/{}@{}", parts[0].0, parts[0].2.as_deref().unwrap_or(""));
    let headers = || st.downloads.headers.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(h) = headers().iter().find(|h| h.0 == key) {
        return Ok(h.1.clone());
    }
    let h = Arc::new(header(parts, repo)?);
    let mut c = headers();
    c.retain(|x| x.0 != key);
    c.push((key, h.clone()));
    let extra = c.len().saturating_sub(HEADER_CACHE);
    c.drain(..extra);
    Ok(h)
}

/// How each model file of a repository would load here with `ctx` tokens of context. One file's header is read
/// (`exact`); the other quantizations of the same model are estimated from it by size. Files of other models are left
/// out. `drafter` is the repository's DFlash drafter, if Ocak can use it with this model here.
pub(crate) fn fit(st: &AppState, repo: &str, ctx: usize, free: ocak_engine::fit::FreeMem) -> Result<Value, String> {
    if !valid_repo(repo) {
        return Err("invalid repository name".into());
    }
    type Parts = Vec<(String, u64, Option<String>)>;
    let tree = tree(repo)?;
    let models: Vec<Parts> = tree
        .iter()
        .filter_map(|f| {
            let name = f.0.rsplit('/').next().unwrap_or(&f.0);
            let lower = name.to_lowercase();
            let companion = ocak_gguf::catalog::companion_folder(&f.0).is_some();
            if companion || lower.contains("dflash") || lower.contains("-dspark") || ["mmproj", "mtp-"].iter().any(|p| lower.starts_with(p))
            {
                return None;
            }
            match ocak_gguf::split_name(Path::new(name)) {
                Some((_, 1, _)) => split_group(&tree, &f.0),
                Some(_) => None,
                None => Some(vec![f.clone()]),
            }
        })
        .collect();
    let size = |p: &Parts| p.iter().map(|x| x.1).sum::<u64>();
    // The most used quantization, else the middle size: the estimates for the others start from it.
    let mut by_size: Vec<&Parts> = models.iter().collect();
    by_size.sort_by_key(|p| size(p));
    let Some(reference) = by_size
        .iter()
        .find(|p| quant_of(&p[0].0) == "Q4_K_M")
        .or_else(|| by_size.get(by_size.len() / 2))
        .copied()
    else {
        return Ok(json!({ "repo": repo, "files": [] }));
    };
    let head = cached_header(st, repo, reference)?;
    let stem = model_stem(&reference[0].0);
    let gpus = ocak_engine::fit::Gpus::now();
    let mut out = Vec::new();
    for m in models.iter().filter(|m| model_stem(&m[0].0) == stem) {
        let exact = m[0].0 == reference[0].0;
        let report = if exact {
            gpus.assess(&head, st.cfg.backend, ctx, free)
        } else {
            let g = head.scaled(size(m)).map_err(|e| e.to_string())?;
            gpus.assess(&g, st.cfg.backend, ctx, free)
        };
        out.push(match report {
            Ok(r) => json!({ "path": m[0].0, "exact": exact, "fit": r }),
            Err(e) => json!({ "path": m[0].0, "exact": exact, "error": e.to_string() }),
        });
    }
    let base = |p: &'_ str| p.rsplit('/').next().unwrap_or(p).to_string();
    let names: Vec<(String, u64)> = tree.iter().map(|f| (base(&f.0), f.1)).collect();
    let drafter = ocak_engine::drafter::pick(names.iter().map(|(n, s)| (n.as_str(), *s)), &base(&reference[0].0))
        .and_then(|name| tree.iter().find(|f| base(&f.0) == name))
        .filter(|f| {
            // Without its header there is no telling, so it is not offered.
            cached_header(st, repo, std::slice::from_ref(f)).is_ok_and(|d| ocak_engine::drafter::usable(&head, &d, st.cfg.backend))
        })
        .map(|f| json!({ "path": f.0, "name": base(&f.0), "size": f.1 }));
    Ok(json!({ "repo": repo, "ctx": ctx, "files": out, "drafter": drafter }))
}

/// Free bytes available to the caller on the file system holding `dir` (an existing ancestor).
#[cfg(windows)]
pub(crate) fn free_bytes(dir: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    extern "system" {
        fn GetDiskFreeSpaceExW(dir_name: *const u16, free_bytes_avail: *mut u64, total_bytes: *mut u64, total_free_bytes: *mut u64) -> i32;
    }
    let mut p = if dir.as_os_str().is_empty() { Path::new(".") } else { dir };
    while !p.exists() {
        match p.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => p = parent,
            _ => {
                p = Path::new(".");
                break;
            }
        }
    }
    let wide: Vec<u16> = p.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    let mut avail = 0u64;
    // SAFETY: `wide` is NUL-terminated UTF-16 and `avail` is a valid out-pointer; optional pointers may be null.
    let ok = unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut avail, std::ptr::null_mut(), std::ptr::null_mut()) };
    (ok != 0).then_some(avail)
}

/// Not known here: the space check is skipped, and a full disk fails the download with a write error.
#[cfg(not(any(unix, windows)))]
pub(crate) fn free_bytes(_dir: &Path) -> Option<u64> {
    None
}

/// Free bytes on the file system holding `dir` (an existing ancestor).
#[cfg(unix)]
pub(crate) fn free_bytes(dir: &Path) -> Option<u64> {
    let mut p = dir;
    while !p.exists() {
        p = p.parent()?;
    }
    let c = std::ffi::CString::new(p.as_os_str().as_encoded_bytes()).ok()?;
    let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: `c` is a valid NUL-terminated path and `s` a properly sized out-parameter.
    (unsafe { libc::statvfs(c.as_ptr(), &mut s) } == 0).then(|| (s.f_bavail as u64).saturating_mul(s.f_frsize as u64))
}

/// Queues the download of `paths` (GGUF files of `repo`; sizes and digests come from Hugging Face, not the client).
pub(crate) fn start(st: &Arc<AppState>, repo: &str, paths: &[String]) -> Result<Value, String> {
    if !valid_repo(repo) {
        return Err("invalid repository name".into());
    }
    if paths.is_empty() || paths.len() > 16 {
        return Err("choose between 1 and 16 files".into());
    }
    let dir = repo_dir(st, repo).ok_or("no models directory configured")?;
    let tree = tree(repo)?;
    let mut files = Vec::new();
    for p in paths {
        let (path, size, sha) = tree
            .iter()
            .find(|(tp, ..)| tp == p)
            .ok_or_else(|| format!("{p}: not a GGUF file of {repo}"))?;
        // A split model downloads as all its parts, whichever part was chosen.
        let parts = if ocak_gguf::split_name(Path::new(path.rsplit('/').next().unwrap_or(path))).is_some_and(|s| s.2 > 1) {
            split_group(&tree, path).ok_or_else(|| format!("{p}: some parts of this split model are missing from the repository"))?
        } else {
            vec![(path.clone(), *size, sha.clone())]
        };
        for (path, size, sha) in parts {
            if files.iter().any(|f: &JobFile| f.path == path) {
                continue;
            }
            let name = dest_name(repo, &path);
            if !safe_file_name(&name) {
                return Err(format!("{path}: this file name cannot be saved safely"));
            }
            // Two files of different folders (`Q4/model.gguf`, `Q8/model.gguf`) would overwrite each other.
            if files.iter().any(|f: &JobFile| f.name == name) {
                return Err(format!("{path}: another chosen file would be saved under the same name ({name})"));
            }
            files.push(JobFile {
                dest: dest_path(&dir, &path, &name),
                name,
                path,
                size,
                sha256: sha,
            });
        }
    }
    if files.len() > 64 {
        return Err("more than 64 files in one download".into());
    }
    launch(st, repo, files)
}

/// Queues a job for `files` (checked for free space and for a running download of the same file).
fn launch(st: &Arc<AppState>, repo: &str, files: Vec<JobFile>) -> Result<Value, String> {
    let dir = repo_dir(st, repo).ok_or("no models directory configured")?;
    let dl = &st.downloads;
    // Bytes still to fetch (finished files and partial downloads count as done), against free space, with a margin.
    let have = |f: &JobFile| {
        if std::fs::metadata(&f.dest).ok().is_some_and(|m| m.len() == f.size) {
            f.size
        } else {
            std::fs::metadata(part_path(&f.dest)).map(|m| m.len().min(f.size)).unwrap_or(0)
        }
    };
    let need: u64 = files.iter().map(|f| f.size - have(f)).sum();
    if let Some(free) = free_bytes(&dir) {
        if need + (1 << 30) > free {
            return Err(format!(
                "not enough disk space: {:.1} GB needed, {:.1} GB free",
                need as f64 / 1e9,
                free as f64 / 1e9
            ));
        }
    }
    {
        let jobs = dl.jobs.lock().unwrap_or_else(|e| e.into_inner());
        // A cancelled job still winding down does not count: the new one waits for the download slot it holds.
        let busy = |j: &Job| {
            !j.cancel.load(Ordering::Relaxed)
                && matches!(
                    *j.state.lock().unwrap_or_else(|e| e.into_inner()),
                    JobState::Queued | JobState::Running | JobState::Verifying
                )
        };
        if jobs
            .iter()
            .any(|j| busy(j) && j.files.iter().any(|f| files.iter().any(|n| n.dest == f.dest)))
        {
            return Err("already downloading".into());
        }
    }
    let total = files.iter().map(|f| f.size).sum();
    let job = Arc::new(Job {
        id: dl.next.fetch_add(1, Ordering::Relaxed) + 1,
        repo: repo.to_string(),
        files,
        total,
        done: AtomicU64::new(0),
        speed: AtomicU64::new(0),
        state: Mutex::new(JobState::Queued),
        cancel: AtomicBool::new(false),
        current: Mutex::new(String::new()),
    });
    dl.jobs.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::clone(&job));
    persist(st);
    let st2 = Arc::clone(st);
    let j2 = Arc::clone(&job);
    std::thread::Builder::new()
        .name("hf-download".into())
        .spawn(move || run(&st2, &j2))
        .map_err(|e| e.to_string())?;
    Ok(job_json(&job))
}

/// The catalog id a downloaded file will have: its name without `.gguf`, and for a part of a split model the name
/// without the `-00001-of-0000N` suffix.
pub(crate) fn model_id(name: &str) -> String {
    match ocak_gguf::split_name(Path::new(name)) {
        Some((prefix, _, count)) if count > 1 => prefix,
        _ => name.trim_end_matches(".gguf").to_string(),
    }
}

fn part_path(dest: &Path) -> PathBuf {
    let mut p = dest.as_os_str().to_owned();
    p.push(".part");
    PathBuf::from(p)
}

fn run(st: &Arc<AppState>, job: &Arc<Job>) {
    let _slot = st.downloads.slot.lock().unwrap_or_else(|e| e.into_inner());
    if job.cancel.load(Ordering::Relaxed) {
        *job.state.lock().unwrap_or_else(|e| e.into_inner()) = JobState::Cancelled;
        persist(st);
        return;
    }
    *job.state.lock().unwrap_or_else(|e| e.into_inner()) = JobState::Running;
    let mut base = 0u64;
    for f in &job.files {
        *job.current.lock().unwrap_or_else(|e| e.into_inner()) = f.name.clone();
        let r = fetch(job, f, base);
        if r.is_ok() {
            base += f.size;
            job.done.store(base, Ordering::Relaxed);
        }
        if let Err(e) = r {
            let cancelled = job.cancel.load(Ordering::Relaxed);
            *job.state.lock().unwrap_or_else(|e| e.into_inner()) = if cancelled { JobState::Cancelled } else { JobState::Failed(e) };
            persist(st);
            st.rescan();
            return;
        }
    }
    *job.state.lock().unwrap_or_else(|e| e.into_inner()) = JobState::Done;
    persist(st);
    let n = st.rescan();
    tracing::info!(repo = %job.repo, models = n, "download finished, catalog rescanned");
}

fn file_sha256(path: &Path) -> Option<String> {
    use sha2::{Digest, Sha256};
    let mut r = std::fs::File::open(path).ok()?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = r.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Some(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Downloads one file to `<dest>.part` (resuming a partial one), checks size and SHA-256, renames it into place.
fn fetch(job: &Job, f: &JobFile, base: u64) -> Result<(), String> {
    use sha2::{Digest, Sha256};
    if std::fs::metadata(&f.dest).ok().is_some_and(|m| m.len() == f.size) {
        // Same size is not proof: a corrupt or different file of that size would never be fetched again. Hugging Face
        // publishes the digest of GGUF files, so check it.
        match &f.sha256 {
            Some(want) if file_sha256(&f.dest).as_deref() != Some(want.as_str()) => {
                let _ = std::fs::remove_file(&f.dest);
            }
            _ => return Ok(()), // already downloaded
        }
    }
    if let Some(d) = f.dest.parent() {
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    let part = part_path(&f.dest);
    let mut have = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
    if have > f.size {
        have = 0;
    }
    let mut hasher = Sha256::new();
    if have > 0 {
        // Resume: the digest covers the whole file, so hash what is already there.
        let mut r = std::fs::File::open(&part).map_err(|e| e.to_string())?.take(have);
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let n = r.read(&mut buf).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
    }
    job.done.store(base + have, Ordering::Relaxed);
    let url = file_url(&job.repo, &f.path);
    if have < f.size {
        let mut req = agent(None).get(&url);
        if let Some(t) = token() {
            req = req.header("Authorization", &format!("Bearer {t}"));
        }
        if have > 0 {
            req = req.header("Range", &format!("bytes={have}-"));
        }
        let resp = req.call().map_err(|e| match e {
            ureq::Error::StatusCode(401 | 403) => "gated or private repository: set HF_TOKEN".to_string(),
            e => format!("download failed: {e}"),
        })?;
        let resumed = resp.status().as_u16() == 206;
        if resumed {
            // `bytes START-END/TOTAL`: appending anywhere but at `have` would corrupt the file.
            let start = resp
                .headers()
                .get("content-range")
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.strip_prefix("bytes "))
                .and_then(|v| v.split(['-', '/']).next())
                .and_then(|v| v.trim().parse::<u64>().ok());
            if start != Some(have) {
                let _ = std::fs::remove_file(&part);
                return Err("the server resumed at a different offset: start the download again".into());
            }
        }
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(!resumed)
            .open(&part)
            .map_err(|e| format!("{}: {e}", part.display()))?;
        if resumed {
            file.seek(std::io::SeekFrom::Start(have)).map_err(|e| e.to_string())?;
        } else {
            have = 0;
            hasher = Sha256::new();
        }
        // The body is read on a worker thread so a stalled connection fails after `STALL` instead of hanging this
        // thread (and the single download slot) in a read that cannot be interrupted.
        let (tx, rx) = std::sync::mpsc::sync_channel::<std::io::Result<Vec<u8>>>(2);
        let mut reader = resp.into_body().into_reader();
        std::thread::spawn(move || loop {
            let mut buf = vec![0u8; 1 << 20];
            match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    buf.truncate(n);
                    if tx.send(Ok(buf)).is_err() {
                        break;
                    }
                }
                Err(e) => {
                    let _ = tx.send(Err(e));
                    break;
                }
            }
        });
        let mut stalled = 0u64;
        let mut tick = (Instant::now(), have);
        loop {
            if job.cancel.load(Ordering::Relaxed) {
                return Err("cancelled".into());
            }
            let buf = match rx.recv_timeout(Duration::from_secs(2)) {
                Ok(chunk) => chunk.map_err(|e| format!("download interrupted: {e}"))?,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    stalled += 2;
                    if stalled >= STALL.as_secs() {
                        return Err("the connection stalled: start the download again to resume".into());
                    }
                    continue;
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            };
            stalled = 0;
            let n = buf.len();
            file.write_all(&buf[..n]).map_err(|e| format!("write failed: {e}"))?;
            hasher.update(&buf[..n]);
            have += n as u64;
            if have > f.size {
                return Err("the server sent more data than the file size".into());
            }
            job.done.store(base + have, Ordering::Relaxed);
            let dt = tick.0.elapsed();
            if dt >= Duration::from_millis(800) {
                job.speed
                    .store(((have - tick.1) as f64 / dt.as_secs_f64()) as u64, Ordering::Relaxed);
                tick = (Instant::now(), have);
            }
        }
        file.flush().map_err(|e| e.to_string())?;
    }
    if have != f.size {
        return Err(format!(
            "incomplete download ({have} of {} bytes): start it again to resume",
            f.size
        ));
    }
    *job.state.lock().unwrap_or_else(|e| e.into_inner()) = JobState::Verifying;
    if let Some(want) = &f.sha256 {
        let got: String = hasher.finalize().iter().map(|b| format!("{b:02x}")).collect();
        if &got != want {
            let _ = std::fs::remove_file(&part);
            return Err(format!("{}: checksum mismatch, the file was discarded", f.name));
        }
    }
    // On disk before it gets its name, so a power loss cannot leave a damaged file that looks complete.
    if let Ok(file) = std::fs::OpenOptions::new().write(true).open(&part) {
        let _ = file.sync_all();
    }
    *job.state.lock().unwrap_or_else(|e| e.into_inner()) = JobState::Running;
    std::fs::rename(&part, &f.dest).map_err(|e| format!("rename failed: {e}"))?;
    Ok(())
}

fn job_json(j: &Job) -> Value {
    let state = j.state.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let (state, error) = match state {
        JobState::Queued => ("queued", None),
        JobState::Running => ("running", None),
        JobState::Verifying => ("verifying", None),
        JobState::Done => ("done", None),
        JobState::Failed(e) => ("failed", Some(e)),
        JobState::Cancelled => ("cancelled", None),
        JobState::Interrupted => ("interrupted", None),
    };
    json!({
        "id": j.id,
        "repo": j.repo,
        "files": j.files.iter().map(|f| json!({ "name": f.name, "size": f.size, "model": model_id(&f.name) })).collect::<Vec<_>>(),
        "current": *j.current.lock().unwrap_or_else(|e| e.into_inner()),
        "total": j.total,
        "done": j.done.load(Ordering::Relaxed),
        "speed": if state == "running" { j.speed.load(Ordering::Relaxed) } else { 0 },
        "state": state,
        "error": error,
    })
}

pub(crate) fn list(st: &AppState) -> Value {
    let jobs = st.downloads.jobs.lock().unwrap_or_else(|e| e.into_inner());
    let dir = st.cfg.models_dirs.first();
    json!({
        "downloads": jobs.iter().rev().map(|j| job_json(j)).collect::<Vec<_>>(),
        "models_dir": dir.map(|d| d.display().to_string()),
        "free_bytes": dir.and_then(|d| free_bytes(d)),
        "token": token().is_some(),
    })
}

pub(crate) fn cancel(st: &AppState, id: u64) -> bool {
    let jobs = st.downloads.jobs.lock().unwrap_or_else(|e| e.into_inner());
    match jobs.iter().find(|j| j.id == id) {
        Some(j) => {
            j.cancel.store(true, Ordering::Relaxed);
            true
        }
        None => false,
    }
}

/// Forgets finished, failed, cancelled and interrupted jobs.
pub(crate) fn clear(st: &AppState) {
    st.downloads.jobs.lock().unwrap_or_else(|e| e.into_inner()).retain(|j| {
        matches!(
            *j.state.lock().unwrap_or_else(|e| e.into_inner()),
            JobState::Queued | JobState::Running | JobState::Verifying
        )
    });
    persist(st);
}

pub(crate) enum ResumeError {
    /// No download has this id.
    NotFound,
    /// The request was refused or the job could not be started.
    Failed(String),
}

/// Starts a new job for the files of a stopped one (failed, cancelled or interrupted), from the partial files on disk.
/// The old job is replaced by the new one.
pub(crate) fn resume(st: &Arc<AppState>, id: u64) -> Result<Value, ResumeError> {
    let (repo, files) = {
        let jobs = st.downloads.jobs.lock().unwrap_or_else(|e| e.into_inner());
        let j = jobs.iter().find(|j| j.id == id).ok_or(ResumeError::NotFound)?;
        let stopped = matches!(
            *j.state.lock().unwrap_or_else(|e| e.into_inner()),
            JobState::Failed(_) | JobState::Cancelled | JobState::Interrupted
        );
        if !stopped {
            return Err(ResumeError::Failed("the download is not stopped".into()));
        }
        (j.repo.clone(), j.files.clone())
    };
    let r = launch(st, &repo, files).map_err(ResumeError::Failed)?;
    st.downloads.jobs.lock().unwrap_or_else(|e| e.into_inner()).retain(|j| j.id != id);
    persist(st);
    Ok(r)
}

const JOBS_FILE: &str = ".ocak-downloads.json";

fn jobs_file(st: &AppState) -> Option<PathBuf> {
    st.cfg.models_dirs.first().map(|d| d.join(JOBS_FILE))
}

/// Writes the job list next to the models (atomically), so a restart does not forget what was downloading.
fn persist(st: &AppState) {
    let Some(path) = jobs_file(st) else { return };
    let jobs: Vec<Value> = st
        .downloads
        .jobs
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|j| {
            let mut v = job_json(j);
            v["files"] = j
                .files
                .iter()
                .map(|f| json!({ "path": f.path, "name": f.name, "size": f.size, "sha256": f.sha256 }))
                .collect();
            v
        })
        .collect();
    let body = json!({ "jobs": jobs }).to_string();
    let tmp = path.with_extension("json.tmp");
    if std::fs::create_dir_all(path.parent().unwrap_or(Path::new("."))).is_ok()
        && std::fs::write(&tmp, body).is_ok()
        && std::fs::rename(&tmp, &path).is_err()
    {
        let _ = std::fs::remove_file(&tmp);
    }
}

/// Loads the jobs a previous run left behind. Jobs that were still going are marked interrupted: nothing resumes by
/// itself, the Downloads page offers Resume. Destination paths are rebuilt from the repo and file name, never read from
/// the file.
pub(crate) fn restore(st: &AppState) {
    let Some(path) = jobs_file(st) else { return };
    let Ok(text) = std::fs::read_to_string(&path) else { return };
    let Ok(v) = serde_json::from_str::<Value>(&text) else { return };
    let mut jobs = st.downloads.jobs.lock().unwrap_or_else(|e| e.into_inner());
    let mut newest = 0;
    // Stored newest first (the list endpoint reverses); push oldest first.
    for jv in v["jobs"].as_array().into_iter().flatten().rev().take(100) {
        let (Some(id), Some(repo)) = (jv["id"].as_u64(), jv["repo"].as_str()) else {
            continue;
        };
        let Some(dir) = valid_repo(repo).then(|| repo_dir(st, repo)).flatten() else {
            continue;
        };
        let mut files = Vec::new();
        for f in jv["files"].as_array().into_iter().flatten() {
            let (Some(name), Some(size)) = (f["name"].as_str(), f["size"].as_u64()) else {
                continue;
            };
            if !safe_file_name(name) {
                continue;
            }
            let path = f["path"].as_str().unwrap_or(name);
            files.push(JobFile {
                path: path.to_string(),
                name: name.to_string(),
                size,
                sha256: f["sha256"].as_str().filter(|h| h.len() == 64).map(str::to_string),
                dest: dest_path(&dir, path, name),
            });
        }
        if files.is_empty() {
            continue;
        }
        let state = match jv["state"].as_str() {
            Some("done") => JobState::Done,
            Some("failed") => JobState::Failed(jv["error"].as_str().unwrap_or("failed").to_string()),
            Some("cancelled") => JobState::Cancelled,
            _ => JobState::Interrupted,
        };
        // Bytes on disk: finished files and the partial one.
        let on_disk: u64 = files
            .iter()
            .map(|f| match std::fs::metadata(&f.dest) {
                Ok(m) if m.len() == f.size => f.size,
                _ => std::fs::metadata(part_path(&f.dest)).map(|m| m.len().min(f.size)).unwrap_or(0),
            })
            .sum();
        newest = newest.max(id);
        jobs.push(Arc::new(Job {
            id,
            repo: repo.to_string(),
            total: files.iter().map(|f| f.size).sum(),
            done: AtomicU64::new(if state == JobState::Done {
                files.iter().map(|f| f.size).sum()
            } else {
                on_disk
            }),
            files,
            speed: AtomicU64::new(0),
            state: Mutex::new(state),
            cancel: AtomicBool::new(false),
            current: Mutex::new(String::new()),
        }));
    }
    st.downloads.next.store(newest, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    #[test]
    fn model_stem_groups_quantizations_of_one_model() {
        let s = super::model_stem;
        assert_eq!(s("Qwen3-4B-Q4_K_M.gguf"), s("sub/Qwen3-4B-UD-IQ2_XXS.gguf"));
        assert_eq!(s("Qwen3-4B-Q4_K_M.gguf"), s("BF16/Qwen3-4B-BF16-00001-of-00002.gguf"));
        assert_ne!(s("Qwen3-4B-Q4_K_M.gguf"), s("Qwen3-8B-Q4_K_M.gguf"));
    }

    use super::*;

    #[test]
    fn file_names_cannot_leave_the_models_directory() {
        for ok in ["model-Q4_K_M.gguf", "mmproj-F16.gguf", "gemma-3-4b-it-UD-Q4_K_XL.gguf", "a b.gguf"] {
            assert!(safe_file_name(ok), "{ok}");
        }
        for bad in [
            "",
            ".",
            "..",
            ".hidden.gguf",
            "\\evil.gguf",
            "C:\\evil.gguf",
            "C:evil.gguf",
            "a/b.gguf",
            "x\u{0}y.gguf",
            "nul.gguf",
            "COM1.gguf",
            "lpt9.txt",
            "trailing.",
            "bad|name.gguf",
            "q?.gguf",
        ] {
            assert!(!safe_file_name(bad), "{bad:?}");
        }
        // A remote path's last segment is what is checked: `dir/..` and backslash names are refused.
        assert!(!safe_file_name(&dest_name("o/r", "dir/..")));
        assert!(!safe_file_name(&dest_name("o/r", "dir/\\evil.gguf")));
    }

    #[test]
    fn names_quants_and_repos() {
        assert_eq!(quant_of("gemma-3-4b-it-Q4_K_M.gguf"), "Q4_K_M");
        assert_eq!(quant_of("gemma-3-4b-it-UD-Q4_K_XL.gguf"), "UD-Q4_K_XL");
        assert_eq!(quant_of("Qwen3-8B-IQ2_XXS.gguf"), "IQ2_XXS");
        assert_eq!(quant_of("gemma-3-4b-it-BF16.gguf"), "BF16");
        assert_eq!(quant_of("mmproj-F16.gguf"), "F16");
        assert_eq!(quant_of("big-model-Q4_K_M-00001-of-00003.gguf"), "Q4_K_M");
        assert_eq!(split_part("big-model-Q4_K_M-00002-of-00003.gguf"), Some((2, 3)));
        assert_eq!(split_part("gemma-3-4b-it-Q4_K_M.gguf"), None);
        assert!(valid_repo("unsloth/gemma-3-4b-it-GGUF"));
        assert!(!valid_repo("../etc"));
        assert!(!valid_repo("a/b/c"));
        assert!(!valid_repo("owner/.hidden"));
        assert_eq!(
            dest_name("unsloth/gemma-3-4b-it-GGUF", "mmproj-F16.gguf"),
            "mmproj-gemma-3-4b-it-F16.gguf"
        );
        assert_eq!(
            dest_name("unsloth/gemma-3-4b-it-GGUF", "sub/gemma-3-4b-it-Q4_K_M.gguf"),
            "gemma-3-4b-it-Q4_K_M.gguf"
        );
        assert_eq!(dest_name("x/Foo-GGUF", "mmproj-Foo-f16.gguf"), "mmproj-Foo-f16.gguf");
        assert_eq!(enc("a b/ç"), "a%20b%2F%C3%A7");
        let dest = |path: &str| dest_path(Path::new("m"), path, &dest_name("o/r", path));
        assert_eq!(dest("vision/x-vision-F16.gguf"), Path::new("m/x-vision-F16.gguf"));
        assert_eq!(dest("token2wav-gguf/encoder.gguf"), Path::new("m/token2wav-gguf/encoder.gguf"));
        assert_eq!(dest("../tts/x.gguf"), Path::new("m/x.gguf"));
    }

    fn state_in(dir: &Path) -> Arc<AppState> {
        AppState::new(crate::ServerConfig {
            models_dirs: vec![dir.to_path_buf()],
            ..Default::default()
        })
    }

    #[test]
    fn jobs_survive_a_restart_as_interrupted() {
        let dir = std::env::temp_dir().join(format!("ocak-hf-restore-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("o_r")).unwrap();
        // A partial download on disk: 3 of 10 bytes.
        std::fs::write(dir.join("o_r").join("m-Q4.gguf.part"), b"abc").unwrap();
        let file = |name: &str| JobFile {
            path: name.into(),
            name: name.into(),
            size: 10,
            sha256: Some("a".repeat(64)),
            dest: dir.join("o_r").join(name),
        };
        let job = |id: u64, state: JobState, files: Vec<JobFile>| {
            Arc::new(Job {
                id,
                repo: "o/r".into(),
                total: files.iter().map(|f| f.size).sum(),
                files,
                done: AtomicU64::new(0),
                speed: AtomicU64::new(0),
                state: Mutex::new(state),
                cancel: AtomicBool::new(false),
                current: Mutex::new(String::new()),
            })
        };
        let st = state_in(&dir);
        {
            let mut jobs = st.downloads.jobs.lock().unwrap();
            jobs.push(job(4, JobState::Running, vec![file("m-Q4.gguf")]));
            jobs.push(job(5, JobState::Failed("boom".into()), vec![file("n.gguf")]));
        }
        persist(&st);
        // A hand-edited entry with a path in its file name is dropped.
        let path = dir.join(JOBS_FILE);
        let mut v: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        v["jobs"].as_array_mut().unwrap().push(json!({
            "id": 9, "repo": "o/r", "state": "running", "files": [ { "name": "../../evil.gguf", "size": 1 } ]
        }));
        std::fs::write(&path, v.to_string()).unwrap();

        let st2 = state_in(&dir);
        let l = list(&st2);
        let jobs = l["downloads"].as_array().unwrap();
        assert_eq!(jobs.len(), 2, "{l}");
        let by_id = |id: u64| jobs.iter().find(|j| j["id"] == id).unwrap();
        assert_eq!(by_id(4)["state"], "interrupted");
        assert_eq!(by_id(4)["done"], 3);
        assert_eq!(by_id(4)["files"][0]["name"], "m-Q4.gguf");
        assert_eq!(
            (by_id(5)["state"].as_str(), by_id(5)["error"].as_str()),
            (Some("failed"), Some("boom"))
        );
        assert_eq!(st2.downloads.next.load(Ordering::Relaxed), 5);
        // Only stopped jobs can be resumed.
        assert!(resume(&st2, 99).is_err());
        clear(&st2);
        assert!(
            list(&st2)["downloads"].as_array().unwrap().is_empty(),
            "stopped jobs are cleared, running ones are not"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn split_models_are_grouped_by_directory_prefix_and_count() {
        let t = |p: &str| (p.to_string(), 10u64, None);
        let tree = vec![
            t("Q4/m-Q4-00001-of-00002.gguf"),
            t("Q4/m-Q4-00002-of-00002.gguf"),
            t("Q8/m-Q8-00001-of-00003.gguf"),
            t("Q8/m-Q8-00003-of-00003.gguf"),
            t("m-F16.gguf"),
        ];
        let g = split_group(&tree, "Q4/m-Q4-00002-of-00002.gguf").unwrap();
        assert_eq!(
            g.iter().map(|p| p.0.as_str()).collect::<Vec<_>>(),
            ["Q4/m-Q4-00001-of-00002.gguf", "Q4/m-Q4-00002-of-00002.gguf"]
        );
        // The 8-bit model lacks its second part.
        assert!(split_group(&tree, "Q8/m-Q8-00001-of-00003.gguf").is_none());
        assert!(split_group(&tree, "m-F16.gguf").is_none());
        assert_eq!(model_id("m-Q4-00001-of-00002.gguf"), "m-Q4");
        assert_eq!(model_id("m-F16.gguf"), "m-F16");
    }

    #[cfg(windows)]
    #[test]
    fn windows_free_bytes_reports_space_for_existing_and_missing_child() {
        let tmp = std::env::temp_dir();
        let existing = free_bytes(&tmp).expect("free_bytes on temp dir");
        let missing = free_bytes(&tmp.join("ocak-nonexistent-subdir-check")).expect("free_bytes on missing child");
        assert!(existing > 0);
        assert!(missing > 0);
    }
}
