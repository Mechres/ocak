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

fn is_split(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    n.contains("-of-0") && n.ends_with(".gguf")
}

/// Chooses the GGUF to download from a repo listing.
pub fn pick_file<'a>(files: &'a [RepoFile], quant: Option<&str>) -> Result<&'a RepoFile> {
    let base = |f: &RepoFile| f.path.rsplit('/').next().unwrap_or(&f.path).to_ascii_lowercase();
    let ggufs: Vec<&RepoFile> = files
        .iter()
        .filter(|f| base(f).ends_with(".gguf") && !base(f).contains("mmproj"))
        .collect();
    if ggufs.is_empty() {
        bail!("no .gguf files in this repository");
    }
    let list = || ggufs.iter().map(|f| format!("  {}", f.path)).collect::<Vec<_>>().join("\n");
    let whole: Vec<&RepoFile> = ggufs.iter().copied().filter(|f| !is_split(&f.path)).collect();
    let matches = |q: &str| -> Vec<&RepoFile> {
        let q = q.to_ascii_lowercase();
        whole.iter().copied().filter(|f| base(f).contains(&q)).collect()
    };
    let chosen = match quant {
        Some(q) => {
            let m = matches(q);
            // Prefer an exact quant token (`Q4_K_M` over `Q4_K_M_XL`...), then the shortest name.
            m.iter().copied().min_by_key(|f| base(f).len()).ok_or_else(|| {
                if ggufs.iter().any(|f| base(f).contains(&q.to_ascii_lowercase())) {
                    anyhow!("`{q}` is a split GGUF, which Ocak cannot load; pick another quant:\n{}", list())
                } else {
                    anyhow!("no GGUF matching `{q}`; available:\n{}", list())
                }
            })?
        }
        None => {
            if whole.len() == 1 {
                whole[0]
            } else {
                QUANT_PREFERENCE
                    .iter()
                    .find_map(|q| matches(q).into_iter().min_by_key(|f| base(f).len()))
                    .ok_or_else(|| anyhow!("several GGUFs, name one with owner/repo:QUANT; available:\n{}", list()))?
            }
        }
    };
    Ok(chosen)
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

/// Resolves `spec`, downloads it into `dest_dir` (resuming a partial `.part` file) and returns the final path.
pub fn pull(spec: &str, dest_dir: &Path, token: Option<String>) -> Result<PathBuf> {
    let agent = agent();
    let token = token.filter(|t| !t.is_empty());
    let (url, name, size, sha) = match parse_spec(spec)? {
        Spec::Url(u) => {
            let name = u
                .split(['?', '#'])
                .next()
                .unwrap_or(&u)
                .rsplit('/')
                .next()
                .unwrap_or("model.gguf")
                .to_string();
            (u, name, 0, None)
        }
        Spec::Repo { repo, file, quant } => {
            let files = list_repo(&agent, &repo, token.as_deref())?;
            let f = match &file {
                Some(p) => files
                    .iter()
                    .find(|f| f.path == *p)
                    .ok_or_else(|| anyhow!("{p} not found in {repo}"))?,
                None => pick_file(&files, quant.as_deref())?,
            };
            let name = f.path.rsplit('/').next().unwrap_or(&f.path).to_string();
            (
                format!("https://huggingface.co/{repo}/resolve/main/{}", f.path),
                name,
                f.size,
                f.sha256.clone(),
            )
        }
    };
    if !name.to_ascii_lowercase().ends_with(".gguf") {
        bail!("`{name}` is not a .gguf file");
    }
    check_file_name(&name)?;
    std::fs::create_dir_all(dest_dir).with_context(|| format!("creating {}", dest_dir.display()))?;
    let dest = dest_dir.join(&name);
    if dest.exists() && (size == 0 || dest.metadata()?.len() == size) {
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
    let hf_host = url.starts_with("https://huggingface.co/") || url.starts_with("https://hf.co/");
    if let (Some(t), true) = (&token, hf_host) {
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
    fn file_choice() {
        let files = [
            f("README.md"),
            f("m-Q8_0.gguf"),
            f("m-Q4_K_M.gguf"),
            f("m-Q4_K_S.gguf"),
            f("mmproj-F16.gguf"),
        ];
        assert_eq!(pick_file(&files, None).unwrap().path, "m-Q4_K_M.gguf");
        assert_eq!(pick_file(&files, Some("q8_0")).unwrap().path, "m-Q8_0.gguf");
        assert!(pick_file(&files, Some("Q2_K")).is_err());
        // Split GGUFs are never picked by default.
        let split = [
            f("m-Q4_K_M-00001-of-00002.gguf"),
            f("m-Q4_K_M-00002-of-00002.gguf"),
            f("m-Q8_0.gguf"),
        ];
        assert_eq!(pick_file(&split, None).unwrap().path, "m-Q8_0.gguf");
        assert!(pick_file(&split, Some("Q4_K_M")).is_err());
    }
}
