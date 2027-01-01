//! Audio transcription (native Whisper and Qwen3-ASR).
use crate::*;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use ocak_engine::audio::asr::{AsrSegment, Transcript};
use serde_json::json;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

/// The multipart delimiter (`--boundary`) from the first line of the body.
fn multipart_delimiter(body: &[u8]) -> Option<&[u8]> {
    if !body.starts_with(b"--") {
        return None;
    }
    let end = body.windows(2).position(|w| w == b"\r\n")?;
    (end > 2 && end < 200).then(|| &body[..end])
}

/// One part of a multipart body: the value of its `Content-Disposition` header and the range of its data.
struct Part {
    disposition: String,
    data: std::ops::Range<usize>,
}

impl Part {
    fn is_file(&self) -> bool {
        self.disposition.to_ascii_lowercase().contains("filename=")
    }
    fn is_named(&self, name: &str) -> bool {
        let want = format!("name=\"{name}\"");
        self.disposition.split(';').any(|p| p.trim().eq_ignore_ascii_case(&want))
    }
}

/// The parts of a multipart/form-data body, empty when it is none. Headers are only looked for between delimiters, so a
/// file's bytes can never be mistaken for a field. Reads the whole body: not for an async worker.
fn multipart_parts(body: &[u8]) -> Vec<Part> {
    let mut parts = Vec::new();
    let Some(delim) = multipart_delimiter(body) else {
        return parts;
    };
    let mut sep = b"\r\n".to_vec();
    sep.extend_from_slice(delim);
    let mut pos = delim.len();
    // After a delimiter: "--" ends the body, CRLF starts a part.
    while body[pos..].starts_with(b"\r\n") {
        let Some(hdr_end) = body[pos + 2..].windows(4).position(|w| w == b"\r\n\r\n") else {
            break;
        };
        let headers = String::from_utf8_lossy(&body[pos + 2..pos + 2 + hdr_end]);
        let start = pos + 2 + hdr_end + 4;
        let Some(len) = body[start..].windows(sep.len()).position(|w| w == sep.as_slice()) else {
            break;
        };
        let is_disposition = |l: &&str| l.to_ascii_lowercase().starts_with("content-disposition:");
        parts.push(Part {
            disposition: headers.lines().find(is_disposition).unwrap_or_default().to_string(),
            data: start..start + len,
        });
        pos = start + len + sep.len();
    }
    parts
}

/// Value of the simple text field `name`.
fn text_field(body: &[u8], parts: &[Part], name: &str) -> Option<String> {
    let p = parts.iter().find(|p| !p.is_file() && p.is_named(name))?;
    let v = std::str::from_utf8(&body[p.data.clone()]).ok()?.trim();
    (!v.is_empty() && v.len() < 256).then(|| v.to_string())
}

/// What a transcription request carries.
struct Upload {
    model: Option<String>,
    language: Option<String>,
    format: Option<String>,
    /// The audio and the extension of its file name.
    audio: Option<(std::ops::Range<usize>, Option<String>)>,
}

impl Upload {
    fn read(body: &[u8]) -> Self {
        let parts = multipart_parts(body);
        let text = |name| text_field(body, &parts, name);
        Self {
            model: text("model"),
            language: text("language"),
            format: text("response_format"),
            audio: uploaded_audio(body, &parts),
        }
    }
}

/// The audio of a transcription request: the uploaded file of a multipart body, otherwise the whole body. The part named
/// `file` is preferred, also without a `filename`; otherwise the first part that has one.
fn uploaded_audio(body: &[u8], parts: &[Part]) -> Option<(std::ops::Range<usize>, Option<String>)> {
    if multipart_delimiter(body).is_none() {
        return (!body.is_empty()).then_some((0..body.len(), None));
    }
    let p = parts
        .iter()
        .find(|p| p.is_named("file"))
        .or_else(|| parts.iter().find(|p| p.is_file()))?;
    let low = p.disposition.to_ascii_lowercase();
    let ext = low
        .split("filename=")
        .nth(1)
        .map(|f| f.trim_start_matches('"').split(['"', ';']).next().unwrap_or(""))
        .and_then(|f| f.rsplit_once('.').map(|(_, e)| e.trim().to_string()))
        .filter(|e| !e.is_empty() && e.len() <= 8 && e.bytes().all(|b| b.is_ascii_alphanumeric()));
    Some((p.data.clone(), ext))
}

/// `HH:MM:SS,mmm` (SRT) or `HH:MM:SS.mmm` (WebVTT).
fn clock(s: f32, sep: char) -> String {
    let ms = (s.max(0.0) as f64 * 1000.0).round() as u64;
    let (h, m, s) = (ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60);
    format!("{h:02}:{m:02}:{s:02}{sep}{:03}", ms % 1000)
}

/// The transcript in one of OpenAI's response formats.
fn transcript_response(t: &Transcript, format: &str) -> Response {
    let plain = |ct: &'static str, body: String| ([(axum::http::header::CONTENT_TYPE, ct)], body).into_response();
    match format {
        "text" => plain("text/plain; charset=utf-8", format!("{}\n", t.text)),
        "srt" => {
            let cue = |(i, s): (usize, &AsrSegment)| {
                let n = i + 1;
                format!("{n}\n{} --> {}\n{}\n\n", clock(s.start, ','), clock(s.end, ','), s.text)
            };
            plain("text/plain; charset=utf-8", t.segments.iter().enumerate().map(cue).collect())
        }
        "vtt" => {
            let cue = |s: &AsrSegment| format!("{} --> {}\n{}\n\n", clock(s.start, '.'), clock(s.end, '.'), s.text);
            let cues: String = t.segments.iter().map(cue).collect();
            plain("text/vtt; charset=utf-8", format!("WEBVTT\n\n{cues}"))
        }
        "verbose_json" => {
            let segs: Vec<_> = t
                .segments
                .iter()
                .enumerate()
                .map(|(i, s)| json!({ "id": i, "start": s.start, "end": s.end, "text": s.text }))
                .collect();
            Json(json!({
                "task": "transcribe", "language": t.language, "duration": t.duration, "text": t.text, "segments": segs,
            }))
            .into_response()
        }
        _ => Json(json!({ "text": t.text, "language": t.language })).into_response(),
    }
}

pub(crate) async fn audio_transcriptions(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    st.requests_total.fetch_add(1, Ordering::Relaxed);
    // The multipart `model` field picks the model; otherwise any speech model in the catalog. OpenAI's own names
    // (`whisper-1`, `gpt-4o-transcribe`) mean "the speech model" too.
    let raw = body.clone();
    let upload = match tokio::task::spawn_blocking(move || Upload::read(&raw)).await {
        Ok(u) => u,
        Err(e) => return oai_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    let requested = upload.model;
    let any_whisper = requested.as_deref().is_some_and(|m| m.to_ascii_lowercase().contains("whisper"));
    let entry = requested.as_deref().and_then(|m| st.find_model(m)).or_else(|| {
        let catalog = st.catalog();
        let speech = || catalog.iter().filter(|e| e.is_speech());
        speech()
            .find(|e| any_whisper && e.arch == "whisper")
            .or_else(|| speech().next())
            .cloned()
    });
    let Some(entry) = entry else {
        return oai_error(StatusCode::NOT_FOUND, "no speech-recognition model found in the model catalog");
    };
    // `find_model` falls back to a substring match (`model=qwen` finds a chat model): refuse anything that is not a
    // speech model before loading it would evict the active model.
    if !entry.is_speech() {
        return oai_error(StatusCode::BAD_REQUEST, format!("`{}` is not a speech-recognition model", entry.id));
    }
    let language = upload.language;
    let format = upload.format.unwrap_or_else(|| "json".into());
    if !matches!(format.as_str(), "json" | "text" | "verbose_json" | "srt" | "vtt") {
        return oai_error(
            StatusCode::BAD_REQUEST,
            format!("response_format `{format}` is not one of json, text, verbose_json, srt, vtt"),
        );
    }
    let standalone = ocak_gguf::catalog::is_speech_arch(&entry.arch);
    let mmproj_path = ocak_engine::audio::asr::find_mmproj(&entry.path).filter(|_| !standalone);
    // Decode the audio before loading an ASR model: a damaged upload must be a 400 without
    // loading (and evicting) a model.
    let Some((range, ext_hint)) = upload.audio else {
        return oai_error(StatusCode::BAD_REQUEST, "no audio file in the request");
    };
    let samples = match tokio::task::spawn_blocking(move || {
        ocak_engine::audio::decode::decode_audio_mono_16k_hinted(&body[range], ext_hint.as_deref())
    })
    .await
    {
        Ok(Ok(samples)) => samples,
        Ok(Err(e)) => return oai_error(StatusCode::BAD_REQUEST, e.to_string()),
        Err(e) => return oai_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    if let Err(e) = st.ensure_asr(&entry, mmproj_path.as_deref()).await {
        return oai_error(StatusCode::INTERNAL_SERVER_ERROR, e);
    }
    let st_c = Arc::clone(&st);
    let model_id = entry.id.clone();
    let res = tokio::task::spawn_blocking(move || {
        let mut guard = st_c.asr.blocking_lock();
        let Some((aid, eng)) = guard.as_mut() else {
            return Err("ASR engine unloaded".to_string());
        };
        if aid != &model_id {
            return Err("ASR model swapped".to_string());
        }
        let out = eng.transcribe(&samples, language.as_deref());
        match out {
            Ok(text) => {
                st_c.governor.blocking_lock().touch(&model_id, Instant::now());
                Ok(text)
            }
            Err(e) => {
                let msg = e.to_string();
                if e.is_device_lost() {
                    // Dead device: drop the ASR engine so the next request reloads it.
                    tracing::error!(model = %model_id, "GPU device lost in ASR; it reloads on the next request");
                    *guard = None;
                    st_c.governor
                        .blocking_lock()
                        .set_state(&model_id, 0, ocak_sysfs::ModelResidencyState::ColdCatalog, Instant::now());
                }
                Err(msg)
            }
        }
    })
    .await;
    match res {
        Ok(Ok(t)) => transcript_response(&t, &format),
        Ok(Err(e)) => oai_error(StatusCode::BAD_REQUEST, e),
        Err(e) => oai_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn multipart_field(body: &[u8], name: &str) -> Option<String> {
        text_field(body, &multipart_parts(body), name)
    }
    fn uploaded(body: &[u8]) -> Option<(std::ops::Range<usize>, Option<String>)> {
        uploaded_audio(body, &multipart_parts(body))
    }

    fn body(model_after_file: bool) -> Vec<u8> {
        let mut b = Vec::new();
        let field = b"--XX\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nasr-1\r\n";
        let file = b"--XX\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\nRIFF\0\0\0\0WAVEname=\"model\"\r\n\r\nevil\r\n";
        if model_after_file {
            b.extend_from_slice(file);
            b.extend_from_slice(field);
        } else {
            b.extend_from_slice(field);
            b.extend_from_slice(file);
        }
        b.extend_from_slice(b"--XX--\r\n");
        b
    }

    #[test]
    fn multipart_fields_ignore_file_bytes() {
        assert_eq!(multipart_field(&body(false), "model").as_deref(), Some("asr-1"));
        assert_eq!(multipart_field(&body(true), "model").as_deref(), Some("asr-1"));
        assert_eq!(multipart_field(&body(false), "language"), None);
        assert_eq!(multipart_field(b"no multipart here", "model"), None);
    }

    #[tokio::test]
    async fn transcript_formats() {
        let t = Transcript {
            text: "Hi. Bye.".into(),
            language: Some("en".into()),
            segments: vec![
                AsrSegment {
                    start: 0.0,
                    end: 1.5,
                    text: "Hi.".into(),
                },
                AsrSegment {
                    start: 3661.25,
                    end: 3662.0,
                    text: "Bye.".into(),
                },
            ],
            duration: 3662.0,
        };
        let get = |f: &'static str| {
            let r = transcript_response(&t, f);
            async move { String::from_utf8(axum::body::to_bytes(r.into_body(), 1 << 20).await.unwrap().to_vec()).unwrap() }
        };
        assert_eq!(
            get("srt").await,
            "1\n00:00:00,000 --> 00:00:01,500\nHi.\n\n2\n01:01:01,250 --> 01:01:02,000\nBye.\n\n"
        );
        assert!(get("vtt").await.starts_with("WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nHi."));
        assert_eq!(get("text").await, "Hi. Bye.\n");
        assert!(get("json").await.contains(r#""text":"Hi. Bye.""#));
        let v: serde_json::Value = serde_json::from_str(&get("verbose_json").await).unwrap();
        assert_eq!(v["segments"][1]["start"], 3661.25);
    }

    #[test]
    fn multipart_file_finds_the_upload_and_its_extension() {
        let (r, ext) = uploaded(&body(false)).unwrap();
        let b = body(false);
        assert!(b[r.clone()].starts_with(b"RIFF") && b[r].ends_with(b"evil"));
        assert_eq!(ext.as_deref(), Some("wav"));
        // The model field after the file, and a binary file with a dotted name and a second, unnamed-`file` part first.
        assert!(uploaded(&body(true)).is_some());
        let mut m = Vec::new();
        m.extend_from_slice(b"--B\r\nContent-Disposition: form-data; name=\"other\"; filename=\"x.txt\"\r\n\r\nno\r\n");
        m.extend_from_slice(b"--B\r\nContent-Disposition: form-data; name=\"file\"; filename=\"Voice Note.v2.M4A\"\r\n\r\n");
        m.extend_from_slice(&[0, 0, 0, 0x20, b'f', b't', b'y', b'p', 0xFF, 0xFE]);
        m.extend_from_slice(b"\r\n--B--\r\n");
        let (r, ext) = uploaded(&m).unwrap();
        assert_eq!(&m[r], &[0, 0, 0, 0x20, b'f', b't', b'y', b'p', 0xFF, 0xFE]);
        assert_eq!(ext.as_deref(), Some("m4a"));
        assert!(multipart_parts(b"not multipart").is_empty());
        assert!(uploaded(b"--B\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nx\r\n--B--\r\n").is_none());
    }

    /// `(Content-Disposition parameters, data)` of each part -> the audio found and its extension.
    fn audio_of(parts: &[(&str, &[u8])]) -> Option<(Vec<u8>, Option<String>)> {
        let mut b = Vec::new();
        for (disposition, data) in parts {
            b.extend_from_slice(format!("--B\r\nContent-Disposition: form-data; {disposition}\r\n\r\n").as_bytes());
            b.extend_from_slice(data);
            b.extend_from_slice(b"\r\n");
        }
        b.extend_from_slice(b"--B--\r\n");
        uploaded(&b).map(|(r, ext)| (b[r].to_vec(), ext))
    }

    const MODEL: (&str, &[u8]) = ("name=\"model\"", b"asr-1");
    const STREAMED_WAV: &[u8] = b"RIFF\0\0\0\0WAVEdata";

    #[test]
    fn a_wav_ends_with_its_part() {
        // The size fields: 0 (streamed), then 1000, more than the file has.
        for wav in [STREAMED_WAV, b"RIFF\xE8\x03\0\0WAVEdata"] {
            let (audio, ext) = audio_of(&[("name=\"file\"; filename=\"a.wav\"", wav), MODEL]).unwrap();
            assert_eq!(audio, wav);
            assert_eq!(ext.as_deref(), Some("wav"));
        }
    }

    #[test]
    fn a_wav_header_in_a_text_field_is_not_the_upload() {
        let prompt = ("name=\"prompt\"", STREAMED_WAV);
        let (audio, ext) = audio_of(&[prompt, ("name=\"file\"; filename=\"a.mp3\"", b"ID3")]).unwrap();
        assert_eq!(audio, b"ID3");
        assert_eq!(ext.as_deref(), Some("mp3"));
        assert_eq!(audio_of(&[prompt]), None);
    }

    #[test]
    fn a_wav_header_inside_another_format_does_not_cut_it() {
        let mp3 = b"ID3 RIFF\0\0\0\0WAVE tag";
        assert_eq!(audio_of(&[("name=\"file\"; filename=\"a.mp3\"", mp3)]).unwrap().0, mp3);
        assert_eq!(uploaded(mp3), Some((0..mp3.len(), None)));
        assert_eq!(uploaded(b""), None);
    }

    #[test]
    fn a_file_part_needs_no_filename() {
        for data in [STREAMED_WAV, b"ID3"] {
            assert_eq!(audio_of(&[MODEL, ("name=\"file\"", data)]).unwrap().0, data);
        }
    }
}
