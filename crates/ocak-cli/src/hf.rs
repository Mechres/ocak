//! `ocak pull`: download a GGUF model from Hugging Face (or any direct URL) into the models directory.

use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Quantisations tried, best first, when the spec names none.
const QUANT_PREFERENCE: &[&str] = &["q4_k_m", "q4_k_s", "q4_k_xl", "q4_0", "q5_k_m", "q6_k", "q8_0", "iq4_xs", "q3_k_m"];

pub fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_connect(Some(Duration::from_secs(15)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        .user_agent("ocak")
        .build()
        .into()
}

/// Client for `ocak chat`: a cold model load plus a long prefill can take minutes before the
/// first response byte, so the response timeout is far longer than for downloads.
pub fn chat_agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_connect(Some(Duration::from_secs(15)))
        .timeout_recv_response(Some(Duration::from_secs(1800)))
        .user_agent("ocak")
        .build()
        .into()
}

/// What a pull spec resolves to.
#[derive(Debug, PartialEq)]
pub enum Spec {
    /// `https://.../file.gguf`
    Url(String),
    /// `owner/repo[:quant]` (pick a file) or `owner/repo/file.gguf` (exact file).
    Repo {
        repo: String,
        file: Option<String>,
        quant: Option<String>,
    },
}

pub fn parse_spec(spec: &str) -> Result<Spec> {
    if spec.starts_with("http://") || spec.starts_with("https://") {
        // A huggingface.co blob/resolve link maps to the same file; "blob" pages are HTML, so use "resolve".
        return Ok(Spec::Url(spec.replacen("/blob/", "/resolve/", 1)));
    }
    let (path, quant) = match spec.split_once(':') {
        Some((p, q)) if !q.is_empty() => (p, Some(q.to_string())),
        _ => (spec, None),
    };
    let parts: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
    match parts.as_slice() {
        [owner, name] => Ok(Spec::Repo {
            repo: format!("{owner}/{name}"),
            file: None,
            quant,
        }),
        [owner, name, rest @ ..] if path.to_ascii_lowercase().ends_with(".gguf") => Ok(Spec::Repo {
            repo: format!("{owner}/{name}"),
            file: Some(rest.join("/")),
            quant: None,
        }),
        _ => bail!("expected owner/repo, owner/repo:QUANT, owner/repo/file.gguf or a URL, got `{spec}`"),
    }
}

#[derive(Debug, Clone)]
pub struct RepoFile {
    pub path: String,
    pub size: u64,
    pub sha256: Option<String>,
}

fn base_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

/// Every part of the split model `f` belongs to, in order, from the same repository directory; `None` when `f` is an
/// ordinary file, or when the listing lacks a part.
fn split_group<'a>(files: &'a [RepoFile], f: &RepoFile) -> Option<Vec<&'a RepoFile>> {
    let (prefix, _, count) = ocak_gguf::split_name(Path::new(base_name(&f.path)))?;
    let dir = f.path.rsplit_once('/').map_or("", |(d, _)| d);
    (1..=count)
        .map(|i| {
            let want = format!("{prefix}-{i:05}-of-{count:05}.gguf");
            files
                .iter()
                .find(|g| g.path.rsplit_once('/').map_or("", |(d, _)| d) == dir && base_name(&g.path) == want)
        })
        .collect()
}

/// Chooses the model to download from a repo listing: one file, or every part of a split model (first part first).
pub fn pick_file<'a>(files: &'a [RepoFile], quant: Option<&str>) -> Result<Vec<&'a RepoFile>> {
    let base = |f: &RepoFile| base_name(&f.path).to_ascii_lowercase();
    let ggufs: Vec<&RepoFile> = files
        .iter()
        .filter(|f| {
            let b = base(f);
            b.ends_with(".gguf")
                && ocak_gguf::catalog::companion_folder(&f.path).is_none()
                && !b.contains("mmproj")
                && !b.contains("dflash")
                && !b.contains("-dspark")
                && !b.starts_with("mtp-")
        })
        .collect();
    if ggufs.is_empty() {
        bail!("no .gguf files in this repository");
    }
    let list = || ggufs.iter().map(|f| format!("  {}", f.path)).collect::<Vec<_>>().join("\n");
    // The models on offer, each named like the file Ocak lists it as (a split model without its `-0000N-of-0000M`).
    let mut models: Vec<(String, Vec<&'a RepoFile>)> = Vec::new();
    let mut incomplete: Vec<String> = Vec::new();
    for f in &ggufs {
        match ocak_gguf::split_name(Path::new(base_name(&f.path))) {
            None => models.push((base(f), vec![*f])),
            Some((prefix, no, _)) => match split_group(files, f) {
                Some(parts) if no == 1 => models.push((format!("{}.gguf", prefix.to_ascii_lowercase()), parts)),
                Some(_) => {}
                None => incomplete.push(prefix.to_ascii_lowercase()),
            },
        }
    }
    // Shortest name first (`Q4_K_M` over `Q4_K_M_XL`...), a single file before a split model of the same name.
    let best = |q: &str| -> Option<Vec<&'a RepoFile>> {
        let q = q.to_ascii_lowercase();
        models
            .iter()
            .filter(|(n, _)| n.contains(&q))
            .min_by_key(|(n, parts)| (n.len(), parts.len()))
            .map(|(_, parts)| parts.clone())
    };
    match quant {
        Some(q) => best(q).ok_or_else(|| {
            if incomplete.iter().any(|n| n.contains(&q.to_ascii_lowercase())) {
                anyhow!(
                    "`{q}` is a split GGUF with parts missing from the repository; available:\n{}",
                    list()
                )
            } else {
                anyhow!("no GGUF matching `{q}`; available:\n{}", list())
            }
        }),
        None if models.len() == 1 => Ok(models[0].1.clone()),
        None => QUANT_PREFERENCE
            .iter()
            .find_map(|q| best(q))
            .ok_or_else(|| anyhow!("several GGUFs, name one with owner/repo:QUANT; available:\n{}", list())),
    }
}

fn list_repo(agent: &ureq::Agent, repo: &str, token: Option<&str>) -> Result<Vec<RepoFile>> {
    let url = format!("https://huggingface.co/api/models/{repo}/tree/main?recursive=true");
    let mut req = agent.get(&url);
    if let Some(t) = token {
        req = req.header("Authorization", &format!("Bearer {t}"));
    }
    let mut resp = req.call().with_context(|| format!("listing {repo}"))?;
    match resp.status().as_u16() {
        200 => {}
        401 | 403 | 404 => bail!("{repo} not found on Hugging Face (a private or gated repo needs HF_TOKEN)"),
        c => bail!("Hugging Face returned HTTP {c} listing {repo}"),
    }
    let v: Value = resp.body_mut().read_json()?;
    Ok(v.as_array()
        .map(|a| {
            a.iter()
                .filter(|e| e["type"] == "file")
                .filter_map(|e| {
                    Some(RepoFile {
                        path: e["path"].as_str()?.to_string(),
                        size: e["size"].as_u64().unwrap_or(0),
                        sha256: e["lfs"]["oid"].as_str().map(str::to_string),
                    })
                })
                .collect()
        })
        .unwrap_or_default())
}

fn human(b: u64) -> String {
    format!("{:.2} GiB", b as f64 / (1u64 << 30) as f64)
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 4 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// One file to fetch: where from, the name to save it as, its size (0 if unknown) and sha256 (if listed).
struct Download {
    url: String,
    name: String,
    size: u64,
    sha: Option<String>,
}

/// The files `spec` names: one, or every part of a split model.
fn resolve(agent: &ureq::Agent, spec: &str, token: Option<&str>) -> Result<Vec<Download>> {
    Ok(match parse_spec(spec)? {
        Spec::Url(u) => {
            let name = u
                .split(['?', '#'])
                .next()
                .unwrap_or(&u)
                .rsplit('/')
                .next()
                .unwrap_or("model.gguf")
                .to_string();
            vec![Download {
                url: u,
                name,
                size: 0,
                sha: None,
            }]
        }
        Spec::Repo { repo, file, quant } => {
            let files = list_repo(agent, &repo, token)?;
            let chosen = match &file {
                Some(p) => {
                    let f = files
                        .iter()
                        .find(|f| f.path == *p)
                        .ok_or_else(|| anyhow!("{p} not found in {repo}"))?;
                    // Naming any part of a split model fetches the whole model.
                    if ocak_gguf::split_name(Path::new(base_name(&f.path))).is_some() {
                        split_group(&files, f)
                            .ok_or_else(|| anyhow!("{p} is part of a split GGUF whose other parts are missing from {repo}"))?
                    } else {
                        vec![f]
                    }
                }
                None => pick_file(&files, quant.as_deref())?,
            };
            chosen
                .iter()
                .map(|f| Download {
                    url: ocak_server::hf_file_url(&repo, &f.path),
                    name: base_name(&f.path).to_string(),
                    size: f.size,
                    sha: f.sha256.clone(),
                })
                .collect()
        }
    })
}

/// Reads the header of the model `spec` names (as for `pull`) without downloading its weights.
pub fn remote_model(spec: &str, token: Option<String>) -> Result<ocak_gguf::GgufFile> {
    let agent = agent();
    let token = token.filter(|t| !t.is_empty());
    let mut parts = Vec::new();
    for d in resolve(&agent, spec, token.as_deref())? {
        let mut req = agent
            .get(&d.url)
            .header("Range", &format!("bytes=0-{}", ocak_gguf::MAX_HEADER_BYTES - 1));
        if let (Some(t), true) = (token.as_deref(), hf_host(&d.url)) {
            req = req.header("Authorization", &format!("Bearer {t}"));
        }
        let mut resp = req.call().with_context(|| format!("GET {}", d.url))?;
        let len = match resp.status().as_u16() {
            200 => resp.body().content_length(),
            206 => resp
                .headers()
                .get("content-range")
                .and_then(|v| v.to_str().ok()?.rsplit('/').next()?.parse().ok()),
            401 | 403 => bail!("{} refused: this model may need HF_TOKEN and accepted licence terms", d.url),
            c => bail!("HTTP {c} reading {}", d.url),
        };
        let len = if d.size > 0 {
            d.size
        } else {
            len.ok_or_else(|| anyhow!("{} does not say how large the file is", d.url))?
        };
        // Dropping the response closes the connection: only the header is transferred.
        let part = ocak_gguf::read_header(&d.name, len, &mut resp.body_mut().as_reader()).with_context(|| format!("reading {}", d.name))?;
        parts.push(part);
    }
    Ok(ocak_gguf::GgufFile::from_headers(parts)?)
}

fn hf_host(url: &str) -> bool {
    url.starts_with("https://huggingface.co/") || url.starts_with("https://hf.co/")
}

/// Resolves `spec`, downloads it into `dest_dir` (resuming partial `.part` files) and returns the path to load: the
/// file, or the first part of a split model, all of whose parts are downloaded.
pub fn pull(spec: &str, dest_dir: &Path, token: Option<String>) -> Result<PathBuf> {
    let agent = agent();
    let token = token.filter(|t| !t.is_empty());
    let downloads = resolve(&agent, spec, token.as_deref())?;
    if downloads.len() > 1 {
        let total: u64 = downloads.iter().map(|d| d.size).sum();
        eprintln!("Split model: {} parts, {} in all", downloads.len(), human(total));
    }
    let mut first = None;
    for d in downloads {
        let path = download(&agent, token.as_deref(), dest_dir, d)?;
        first.get_or_insert(path);
    }
    first.ok_or_else(|| anyhow!("nothing to download"))
}

/// The DFlash drafter in the repository of the model just pulled to `model`: downloaded next to it if `take`, else mentioned.
pub fn pull_drafter(spec: &str, model: &Path, dest_dir: &Path, token: Option<String>, take: bool) -> Result<()> {
    let Spec::Repo { repo, .. } = parse_spec(spec)? else {
        if take {
            bail!("--drafter needs a Hugging Face repository (owner/repo), not a URL");
        }
        return Ok(());
    };
    let agent = agent();
    let token = token.filter(|t| !t.is_empty());
    let files = list_repo(&agent, &repo, token.as_deref())?;
    let name = model.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let found = ocak_engine::drafter::pick(files.iter().map(|f| (base_name(&f.path), f.size)), name)
        .and_then(|n| files.iter().find(|f| base_name(&f.path) == n));
    let Some(f) = found else {
        if take {
            bail!("no DFlash drafter for {name} in {repo}");
        }
        return Ok(());
    };
    let there = dest_dir.join(base_name(&f.path)).metadata().is_ok_and(|m| m.len() == f.size);
    if there && !take {
        return Ok(());
    }
    // A drafter of another model, or for a model Ocak cannot draft for, would only take up space.
    let d = remote_model(&format!("{repo}/{}", f.path), token.clone())?;
    if !ocak_engine::drafter::usable(&ocak_gguf::GgufFile::open(model)?, &d, ocak_engine::BackendKind::Vulkan) {
        if take {
            bail!("Ocak cannot use {} with {name}", f.path);
        }
        return Ok(());
    }
    if !take {
        eprintln!(
            "This model has a drafter ({}) that makes answers faster on Vulkan, most of all code. To get it:\n  ocak pull {spec} --drafter",
            human(f.size)
        );
        return Ok(());
    }
    let dl = Download {
        url: ocak_server::hf_file_url(&repo, &f.path),
        name: base_name(&f.path).to_string(),
        size: f.size,
        sha: f.sha256.clone(),
    };
    download(&agent, token.as_deref(), dest_dir, dl).map(|_| ())
}

/// Downloads one file into `dest_dir`, resuming a partial `.part` file, and returns its final path.
fn download(agent: &ureq::Agent, token: Option<&str>, dest_dir: &Path, d: Download) -> Result<PathBuf> {
    let Download { url, name, size, sha } = d;
    if !name.to_ascii_lowercase().ends_with(".gguf") {
        bail!("`{name}` is not a .gguf file");
    }
    check_file_name(&name)?;
    std::fs::create_dir_all(dest_dir).with_context(|| format!("creating {}", dest_dir.display()))?;
    let dest = dest_dir.join(&name);
    let mut there = dest.exists() && (size == 0 || dest.metadata()?.len() == size);
    // Same size is not proof. A file that fails the check stays until its replacement is complete.
    if let (true, Some(want)) = (there, &sha) {
        eprint!("verifying sha256 of {}... ", dest.display());
        there = sha256_file(&dest).with_context(|| format!("reading {}", dest.display()))? == *want;
        eprintln!("{}", if there { "ok" } else { "mismatch, downloading again" });
    }
    if there {
        eprintln!(
            "{} already exists ({}), nothing to do",
            dest.display(),
            human(dest.metadata()?.len())
        );
        return Ok(dest);
    }
    let part = dest_dir.join(format!("{name}.part"));
    // What the partial file is a prefix of: a `.part` left by another URL (or another revision) is not resumed.
    let src = dest_dir.join(format!("{name}.part.src"));
    let origin = format!("{url}\n{}\n", sha.as_deref().unwrap_or(""));
    let mut have = part.metadata().map(|m| m.len()).unwrap_or(0);
    if (size > 0 && have > size) || (have > 0 && std::fs::read_to_string(&src).ok().as_deref() != Some(origin.as_str())) {
        have = 0;
    }
    // Killed after the last byte but before the check and rename: nothing left to download.
    if size > 0 && have == size {
        eprintln!("{} is complete", part.display());
        return finish(&part, &src, &dest, sha, None);
    }
    eprintln!(
        "Downloading {name}{}",
        if size > 0 { format!(" ({})", human(size)) } else { String::new() }
    );
    let mut req = agent.get(&url);
    // Only send the token to Hugging Face over https (never to arbitrary or plaintext hosts).
    if let (Some(t), true) = (token, hf_host(&url)) {
        req = req.header("Authorization", &format!("Bearer {t}"));
    }
    if have > 0 {
        req = req.header("Range", &format!("bytes={have}-"));
        eprintln!("resuming at {}", human(have));
    }
    let mut resp = req.call().with_context(|| format!("GET {url}"))?;
    let status = resp.status().as_u16();
    match status {
        200 => have = 0, // server ignored the range (or none was sent): start over
        206 => {
            let range = resp.headers().get("content-range").and_then(|v| v.to_str().ok()).unwrap_or("");
            if !range.starts_with(&format!("bytes {have}-")) {
                bail!(
                    "server resumed at `{range}`, not at byte {have}; delete {} and retry",
                    part.display()
                );
            }
        }
        401 | 403 => bail!("download refused (HTTP {status}): this model may need HF_TOKEN and accepted licence terms"),
        416 => bail!("partial file {} is stale; delete it and retry", part.display()),
        c => bail!("HTTP {c} downloading {url}"),
    }
    let total = if size > 0 {
        size
    } else {
        resp.body().content_length().map(|n| n + have).unwrap_or(0)
    };
    let mut out = if have > 0 {
        std::fs::OpenOptions::new().append(true).open(&part)?
    } else {
        std::fs::write(&src, &origin)?;
        std::fs::File::create(&part)?
    };
    let mut reader = resp.body_mut().as_reader();
    let mut buf = vec![0u8; 1 << 20];
    // A fresh download hashes as it writes, saving a second pass over the file; a resumed one re-reads it.
    let mut hasher = (have == 0 && sha.is_some()).then(Sha256::new);
    let (mut done, start, mut last) = (have, Instant::now(), Instant::now() - Duration::from_secs(1));
    let stderr_tty = std::io::IsTerminal::is_terminal(&std::io::stderr());
    loop {
        let n = reader.read(&mut buf).context("download interrupted (re-run to resume)")?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n])?;
        if let Some(h) = &mut hasher {
            h.update(&buf[..n]);
        }
        done += n as u64;
        if stderr_tty && last.elapsed() > Duration::from_millis(250) {
            last = Instant::now();
            let rate = (done - have) as f64 / start.elapsed().as_secs_f64().max(0.001);
            let pct = if total > 0 {
                format!("{:5.1}%", done as f64 * 100.0 / total as f64)
            } else {
                String::new()
            };
            eprint!(
                "\r  {} / {}  {pct}  {:.1} MB/s   ",
                human(done),
                if total > 0 { human(total) } else { "?".into() },
                rate / 1e6
            );
        }
    }
    out.flush()?;
    drop(out);
    if stderr_tty {
        eprintln!();
    }
    if total > 0 && done != total {
        bail!("incomplete download ({} of {}); re-run to resume", human(done), human(total));
    }
    let digest = hasher.map(|h| h.finalize().iter().map(|b| format!("{b:02x}")).collect::<String>());
    finish(&part, &src, &dest, sha, digest)
}

/// Checks a finished `.part` against the expected sha256 (hashing it unless `digest` came with the download) and moves
/// it into place.
fn finish(part: &Path, src: &Path, dest: &Path, sha: Option<String>, digest: Option<String>) -> Result<PathBuf> {
    if let Some(want) = sha {
        eprint!("verifying sha256... ");
        let got = match digest {
            Some(d) => d,
            None => sha256_file(part)?,
        };
        if got != want {
            let _ = std::fs::remove_file(part);
            let _ = std::fs::remove_file(src);
            bail!("sha256 mismatch (got {got}, expected {want}); partial file removed");
        }
        eprintln!("ok");
    }
    // On disk before it gets its name, so a power loss cannot leave a damaged file that looks complete.
    if let Ok(f) = std::fs::OpenOptions::new().write(true).open(part) {
        let _ = f.sync_all();
    }
    std::fs::rename(part, dest)?;
    let _ = std::fs::remove_file(src);
    eprintln!("saved {}", dest.display());
    Ok(dest.to_path_buf())
}

/// A file name from a repository listing or URL must stay a plain name inside the destination directory: no path
/// separators of any platform, no drive or stream prefix (`C:`, `x:y`), no `..`, no control characters.
fn check_file_name(name: &str) -> Result<()> {
    let plain = std::path::Path::new(name).components().count() == 1
        && matches!(
            std::path::Path::new(name).components().next(),
            Some(std::path::Component::Normal(_))
        )
        && !name.contains(['/', '\\', ':'])
        && !name.chars().any(char::is_control);
    if !plain {
        bail!("refusing to save a download as `{name}`: not a plain file name");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn download_names_stay_inside_the_directory() {
        assert!(check_file_name("Qwen3-4B-Q4_K_M.gguf").is_ok());
        for bad in ["..\\..\\x.gguf", "C:\\Users\\x.gguf", "a/b.gguf", "..", "x:y.gguf", "a\u{1b}b.gguf"] {
            assert!(check_file_name(bad).is_err(), "{bad:?}");
        }
    }

    fn f(p: &str) -> RepoFile {
        RepoFile {
            path: p.into(),
            size: 1,
            sha256: None,
        }
    }

    #[test]
    fn spec_parsing() {
        assert_eq!(
            parse_spec("unsloth/Qwen3-4B-GGUF:Q4_K_M").unwrap(),
            Spec::Repo {
                repo: "unsloth/Qwen3-4B-GGUF".into(),
                file: None,
                quant: Some("Q4_K_M".into())
            }
        );
        assert_eq!(
            parse_spec("a/b/sub/x.gguf").unwrap(),
            Spec::Repo {
                repo: "a/b".into(),
                file: Some("sub/x.gguf".into()),
                quant: None
            }
        );
        assert_eq!(
            parse_spec("https://huggingface.co/a/b/blob/main/x.gguf").unwrap(),
            Spec::Url("https://huggingface.co/a/b/resolve/main/x.gguf".into())
        );
        assert!(parse_spec("justone").is_err());
    }

    #[test]
    fn an_existing_file_is_checked_against_the_listed_sha256() {
        let dir = std::env::temp_dir().join(format!("ocak-pull-existing-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("m.gguf");
        let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/m.gguf", server.local_addr().unwrap());
        let sha = Sha256::digest(b"right").iter().map(|b| format!("{b:02x}")).collect::<String>();
        let pull = |sha: Option<&str>| {
            let d = Download {
                url: url.clone(),
                name: "m.gguf".into(),
                size: 5,
                sha: sha.map(str::to_string),
            };
            download(&agent(), None, &dir, d)
        };
        // Answers two requests, then refuses connections: the first download fails, the second one works.
        let replies = std::thread::spawn(move || {
            for reply in ["HTTP/1.1 500 Error\r\nContent-Length: 0", "HTTP/1.1 200 OK\r\nContent-Length: 5"] {
                let (mut c, _) = server.accept().unwrap();
                let _ = c.read(&mut [0u8; 4096]).unwrap();
                let body = if reply.contains("200") { "right" } else { "" };
                write!(c, "{reply}\r\nConnection: close\r\n\r\n{body}").unwrap();
            }
        });
        std::fs::write(&dest, b"wrong").unwrap();
        assert!(pull(None).is_ok(), "no sha256 listed: the size decides");
        assert!(pull(Some(&sha)).is_err());
        assert_eq!(std::fs::read(&dest).unwrap(), b"wrong", "kept when the download fails");
        pull(Some(&sha)).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"right");
        replies.join().unwrap();
        pull(Some(&sha)).expect("an intact file needs no download");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn file_choice() {
        let files = [
            f("README.md"),
            f("m-Q8_0.gguf"),
            f("m-Q4_K_M.gguf"),
            f("m-Q4_K_S.gguf"),
            f("mmproj-F16.gguf"),
        ];
        let paths = |v: Vec<&RepoFile>| v.iter().map(|f| f.path.clone()).collect::<Vec<_>>();
        assert_eq!(paths(pick_file(&files, None).unwrap()), ["m-Q4_K_M.gguf"]);
        assert_eq!(paths(pick_file(&files, Some("q8_0")).unwrap()), ["m-Q8_0.gguf"]);
        let parts = [
            "audio/o-audio-F16.gguf",
            "vision/o-vision-F16.gguf",
            "tts/o-tts-F16.gguf",
            "sub/o-F16.gguf",
        ];
        let parts: Vec<RepoFile> = parts
            .iter()
            .map(|p| RepoFile {
                path: p.to_string(),
                size: 1,
                sha256: None,
            })
            .collect();
        assert_eq!(paths(pick_file(&parts, Some("F16")).unwrap()), ["sub/o-F16.gguf"]);
        assert!(pick_file(&files, Some("Q2_K")).is_err());
        // A split model comes with every part, first part first, even when the listing has them out of order.
        let split = [
            f("Q4_K_M/m-Q4_K_M-00002-of-00002.gguf"),
            f("Q4_K_M/m-Q4_K_M-00001-of-00002.gguf"),
            f("m-Q8_0.gguf"),
        ];
        let both = ["Q4_K_M/m-Q4_K_M-00001-of-00002.gguf", "Q4_K_M/m-Q4_K_M-00002-of-00002.gguf"];
        assert_eq!(paths(pick_file(&split, Some("Q4_K_M")).unwrap()), both);
        assert_eq!(paths(pick_file(&split, None).unwrap()), both);
        // A single file wins over a split model of the same quant; a split model with a missing part is not offered.
        let mixed = [
            f("m-Q4_K_M-00001-of-00002.gguf"),
            f("m-Q4_K_M-00002-of-00002.gguf"),
            f("m-Q4_K_M.gguf"),
        ];
        assert_eq!(paths(pick_file(&mixed, Some("Q4_K_M")).unwrap()), ["m-Q4_K_M.gguf"]);
        let gap = [f("m-Q6_K-00001-of-00003.gguf"), f("m-Q6_K-00003-of-00003.gguf"), f("m-Q8_0.gguf")];
        let e = pick_file(&gap, Some("Q6_K")).unwrap_err().to_string();
        assert!(e.contains("parts missing"), "{e}");
        assert_eq!(paths(pick_file(&gap, None).unwrap()), ["m-Q8_0.gguf"]);
        // Parts of another directory do not complete a group.
        let dirs = [f("a/m-Q4_K_M-00001-of-00002.gguf"), f("b/m-Q4_K_M-00002-of-00002.gguf")];
        assert!(split_group(&dirs, &dirs[0]).is_none());
    }
}
