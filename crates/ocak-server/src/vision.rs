//! Image and audio input for chat requests: finds the image parts of OpenAI / Anthropic messages and the OpenAI
//! `input_audio` parts, decodes them (base64 `data:` URLs / Anthropic base64 sources / base64 audio files: the server
//! never fetches URLs on a client's behalf) and marks their place in the rendered prompt.
use base64::Engine as _;
use serde_json::Value;

/// What goes where an image is (the layout of llama.cpp `mtmd`); the engine expands the pad token
/// (`ocak_engine::engine::image_pad_token`) to one token per image embedding.
pub(crate) fn image_marker(arch: &str) -> &'static str {
    match arch {
        "gemma4" => "<|image><|image|><image|>",
        "gemma3" => "<start_of_image><image_soft_token><end_of_image>",
        "muse-glimmer" => "<|image_start|><|patch|><|image_end|>",
        _ => "<|vision_start|><|image_pad|><|vision_end|>",
    }
}
/// Stands for an image in message text until the prompt is rendered. Message text is fenced against special
/// tokens (`LITERAL_OPEN`..`LITERAL_CLOSE`), so the real marker has to be spliced in outside the fence; this
/// private-use character survives the fencing, and is stripped from client text so it cannot be forged.
pub(crate) const IMAGE_PLACEHOLDER: char = '\u{E002}';
/// The same for an audio clip.
pub(crate) const AUDIO_PLACEHOLDER: char = '\u{E003}';

/// What goes where an audio clip is (Gemma 4); the engine expands `<|audio|>` to one token per 40 ms.
pub(crate) fn audio_marker() -> &'static str {
    "<|audio><|audio|><audio|>"
}

/// Replaces the placeholders of a rendered prompt by the real image markers (closing and reopening the
/// literal fence around them).
pub(crate) fn splice_markers(prompt: &str, arch: &str) -> String {
    use ocak_tok::tokenizer::{LITERAL_CLOSE, LITERAL_OPEN};
    prompt
        .replace(IMAGE_PLACEHOLDER, &format!("{LITERAL_CLOSE}{}{LITERAL_OPEN}", image_marker(arch)))
        .replace(AUDIO_PLACEHOLDER, &format!("{LITERAL_CLOSE}{}{LITERAL_OPEN}", audio_marker()))
}

/// Placeholders for the tool tags the server writes into messages (Hermes / Qwen XML dialects). Message text is
/// fenced so nothing in it tokenizes as a special token, but these tags are added tokens the model generates as single
/// ids: `splice_tool_tags` puts them back outside the fence after rendering.
pub(crate) const TOOL_CALL_OPEN: char = '\u{E010}';
pub(crate) const TOOL_CALL_CLOSE: char = '\u{E011}';
pub(crate) const TOOL_RESPONSE_OPEN: char = '\u{E012}';
pub(crate) const TOOL_RESPONSE_CLOSE: char = '\u{E013}';
/// Reasoning tags of earlier assistant turns (Qwen3.5 history layout), also added tokens.
pub(crate) const THINK_OPEN: char = '\u{E014}';
pub(crate) const THINK_CLOSE: char = '\u{E015}';
/// LFM2's call tags.
pub(crate) const LFM_CALL_OPEN: char = '\u{E016}';
pub(crate) const LFM_CALL_CLOSE: char = '\u{E017}';
const TOOL_TAGS: [(char, &str); 8] = [
    (TOOL_CALL_OPEN, "<tool_call>"),
    (TOOL_CALL_CLOSE, "</tool_call>"),
    (TOOL_RESPONSE_OPEN, "<tool_response>"),
    (TOOL_RESPONSE_CLOSE, "</tool_response>"),
    (THINK_OPEN, "<think>"),
    (THINK_CLOSE, "</think>"),
    (LFM_CALL_OPEN, "<|tool_call_start|>"),
    (LFM_CALL_CLOSE, "<|tool_call_end|>"),
];

fn is_placeholder(c: char) -> bool {
    c == IMAGE_PLACEHOLDER || c == AUDIO_PLACEHOLDER || TOOL_TAGS.iter().any(|(p, _)| *p == c)
}

/// Replaces the tool-tag placeholders of a rendered prompt by the tags, closing and reopening the literal fence around
/// them.
pub(crate) fn splice_tool_tags(prompt: &str) -> String {
    use ocak_tok::tokenizer::{LITERAL_CLOSE, LITERAL_OPEN};
    if !prompt.chars().any(|c| TOOL_TAGS.iter().any(|(p, _)| *p == c)) {
        return prompt.to_string();
    }
    let mut out = String::with_capacity(prompt.len() + 64);
    for c in prompt.chars() {
        match TOOL_TAGS.iter().find(|(p, _)| *p == c) {
            Some((_, tag)) => {
                out.push(LITERAL_CLOSE);
                out.push_str(tag);
                out.push(LITERAL_OPEN);
            }
            None => out.push(c),
        }
    }
    out
}

/// The tool-tag placeholders of message text replaced by the plain tags (for token counting).
pub(crate) fn plain_tool_tags(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 64);
    for c in text.chars() {
        match TOOL_TAGS.iter().find(|(p, _)| *p == c) {
            Some((_, tag)) => out.push_str(tag),
            None => out.push(c),
        }
    }
    out
}

/// Client text with the placeholder characters removed.
pub(crate) fn clean_text(s: &str) -> String {
    s.chars().filter(|&c| !is_placeholder(c)).collect()
}

pub(crate) const MAX_IMAGES: usize = 8;
const MAX_ENCODED_BYTES: usize = 32 << 20;
const MAX_PIXELS: u64 = 64 << 20;
/// Longest side. A 1 x 20,000,000 image is within the pixel cap but its resize intermediates are gigabytes.
const MAX_SIDE: u32 = 16384;

pub(crate) fn is_image_part(p: &Value) -> bool {
    matches!(p.get("type").and_then(|t| t.as_str()), Some("image_url" | "image" | "input_image"))
}

/// OpenAI `{"type": "input_audio", "input_audio": {"data": <base64>, "format": "wav" | "mp3" | "flac" | "ogg"}}`.
pub(crate) fn is_audio_part(p: &Value) -> bool {
    p.get("type").and_then(|t| t.as_str()) == Some("input_audio")
}

fn is_media_part(p: &Value) -> bool {
    is_image_part(p) || is_audio_part(p)
}

const MAX_AUDIO_SECONDS: usize = 300;

/// One image or audio clip of a request, still encoded.
pub(crate) enum Media {
    Image(Vec<u8>),
    /// A WAV, MP3, FLAC, Ogg Vorbis / Opus, AAC-LC / M4A, ALAC or WebM file.
    Audio(Vec<u8>),
}

impl Media {
    pub(crate) fn bytes(&self) -> &[u8] {
        match self {
            Media::Image(b) | Media::Audio(b) => b,
        }
    }
}

/// The file bytes of an `input_audio` part (the container is recognised from the content; `format` is only checked
/// against the supported names).
/// Names accepted for `input_audio.format`. Only a guard: the container is recognised from the content.
const AUDIO_FORMATS: &[&str] = &[
    "wav", "mp3", "flac", "ogg", "oga", "opus", "aac", "m4a", "mp4", "alac", "webm", "weba", "mka",
];

fn audio_part_bytes(p: &Value) -> Result<Vec<u8>, String> {
    let data = p
        .pointer("/input_audio/data")
        .and_then(|d| d.as_str())
        .ok_or("input_audio part without data")?;
    let format = p.pointer("/input_audio/format").and_then(|f| f.as_str()).unwrap_or("wav");
    if !AUDIO_FORMATS.iter().any(|f| format.eq_ignore_ascii_case(f)) {
        return Err(format!(
            "unsupported audio format {format:?}: send WAV, MP3, FLAC, Ogg (Vorbis / Opus), AAC-LC (aac, m4a), ALAC or WebM"
        ));
    }
    decode_b64(&base64::engine::general_purpose::STANDARD, data)
}

/// Decodes an audio file (WAV, MP3, FLAC, Ogg Vorbis / Opus, AAC-LC, ALAC, WebM) to 16 kHz mono samples, at most `MAX_AUDIO_SECONDS` long.
pub(crate) fn decode_audio(bytes: &[u8]) -> Result<Vec<f32>, String> {
    let pcm = ocak_engine::audio::decode::decode_audio_mono_16k(bytes).map_err(|e| e.to_string())?;
    if pcm.is_empty() {
        return Err("empty audio clip".into());
    }
    if pcm.len() > MAX_AUDIO_SECONDS * ocak_engine::audio::gemma::SAMPLE_RATE {
        return Err(format!("audio clips are limited to {MAX_AUDIO_SECONDS} s"));
    }
    Ok(pcm)
}

/// The raw (still encoded) bytes of one image part.
fn part_bytes(p: &Value) -> Result<Vec<u8>, String> {
    let b64_engine = base64::engine::general_purpose::STANDARD;
    let from_data_url = |url: &str| -> Result<Vec<u8>, String> {
        let rest = url
            .strip_prefix("data:")
            .ok_or_else(|| "only base64 data: URLs are accepted for images (the server does not fetch remote URLs)".to_string())?;
        let (meta, data) = rest.split_once(',').ok_or("malformed data: URL")?;
        if !meta.ends_with(";base64") {
            return Err("image data: URLs must be base64 encoded".into());
        }
        decode_b64(&b64_engine, data)
    };
    match p.get("type").and_then(|t| t.as_str()) {
        Some("image_url") => {
            let url = p
                .pointer("/image_url/url")
                .or_else(|| p.get("image_url"))
                .and_then(|u| u.as_str())
                .ok_or("image_url part without a url")?;
            from_data_url(url)
        }
        Some("input_image") => from_data_url(
            p.get("image_url")
                .and_then(|u| u.as_str())
                .ok_or("input_image part without image_url")?,
        ),
        _ => match p.pointer("/source/type").and_then(|t| t.as_str()) {
            Some("base64") => decode_b64(
                &b64_engine,
                p.pointer("/source/data")
                    .and_then(|d| d.as_str())
                    .ok_or("image source without data")?,
            ),
            _ => Err("only base64 image sources are accepted (the server does not fetch remote URLs)".into()),
        },
    }
}

fn decode_b64(e: &base64::engine::GeneralPurpose, data: &str) -> Result<Vec<u8>, String> {
    if data.len() / 4 * 3 > MAX_ENCODED_BYTES {
        return Err(format!("image larger than {} MiB", MAX_ENCODED_BYTES >> 20));
    }
    e.decode(data.trim()).map_err(|_| "image data is not valid base64".to_string())
}

fn collect<'a>(content: &'a Value, out: &mut Vec<&'a Value>) {
    if let Some(parts) = content.as_array() {
        for p in parts {
            if is_media_part(p) {
                out.push(p);
            } else if let Some(inner) = p.get("content") {
                collect(inner, out); // Anthropic tool_result blocks
            }
        }
    }
}

/// Like `collect`, but the images inside `tool_result` blocks first: structured tool dialects render a message's
/// tool results ahead of its own text (see `anthropic_messages_to_chat`), and the image order must follow the markers.
fn collect_results_first<'a>(content: &'a Value, out: &mut Vec<&'a Value>) {
    let Some(parts) = content.as_array() else { return };
    let is_result = |p: &Value| p.get("type").and_then(|t| t.as_str()) == Some("tool_result");
    for p in parts.iter().filter(|p| is_result(p)) {
        if let Some(inner) = p.get("content") {
            collect(inner, out);
        }
    }
    for p in parts.iter().filter(|p| !is_result(p)) {
        if is_media_part(p) {
            out.push(p);
        } else if let Some(inner) = p.get("content") {
            collect(inner, out);
        }
    }
}

/// How many images and audio clips the messages carry (they share the per-request limit).
pub(crate) fn count_media(messages: &[Value]) -> usize {
    let mut parts = Vec::new();
    for m in messages {
        if let Some(c) = m.get("content") {
            collect(c, &mut parts);
        }
    }
    parts.len()
}

/// Encoded images and audio clips of all messages, in the order their markers appear in the rendered prompt
/// (`tool_results_first`: the Anthropic route with a structured tool dialect, which moves tool results ahead of the
/// message text).
pub(crate) fn extract_media(messages: &[Value], tool_results_first: bool) -> Result<Vec<Media>, String> {
    let mut parts = Vec::new();
    for m in messages {
        if let Some(c) = m.get("content") {
            if tool_results_first {
                collect_results_first(c, &mut parts);
            } else {
                collect(c, &mut parts);
            }
            if parts.len() > MAX_IMAGES {
                break; // already over the cap: stop before walking the rest of a hostile request
            }
        }
    }
    if parts.len() > MAX_IMAGES {
        return Err(format!("at most {MAX_IMAGES} images and audio clips per request"));
    }
    parts
        .into_iter()
        .map(|p| {
            if is_audio_part(p) {
                audio_part_bytes(p).map(Media::Audio)
            } else {
                part_bytes(p).map(Media::Image)
            }
        })
        .collect()
}

/// Encoded images of all messages (see `extract_media`).
#[cfg(test)]
pub(crate) fn extract_images(messages: &[Value], tool_results_first: bool) -> Result<Vec<Vec<u8>>, String> {
    Ok(extract_media(messages, tool_results_first)?
        .into_iter()
        .map(|m| m.bytes().to_vec())
        .collect())
}

/// Decodes PNG / JPEG into interleaved RGB8 after checking the dimensions, so a small file cannot
/// claim a huge canvas.
pub(crate) fn decode_rgb(bytes: &[u8]) -> Result<(Vec<u8>, usize, usize), String> {
    let reader = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| e.to_string())?;
    let (w, h) = reader.into_dimensions().map_err(|e| format!("unsupported or corrupt image: {e}"))?;
    if w == 0 || h == 0 || w as u64 * h as u64 > MAX_PIXELS || w.max(h) > MAX_SIDE {
        return Err(format!("image of {w}x{h} pixels is out of range (at most {MAX_SIDE} on a side)"));
    }
    let mut reader = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| e.to_string())?;
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(512 << 20);
    reader.limits(limits);
    let img = reader.decode().map_err(|e| format!("unsupported or corrupt image: {e}"))?;
    let rgb = img.to_rgb8();
    Ok((rgb.to_vec(), w as usize, h as usize))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn damaged_images_fail_cleanly() {
        let img = image::RgbImage::from_fn(40, 24, |x, y| image::Rgb([x as u8 * 5, y as u8 * 9, 7]));
        let files = [image::ImageFormat::Png, image::ImageFormat::Jpeg].map(|f| {
            let mut buf = Vec::new();
            img.write_to(&mut std::io::Cursor::new(&mut buf), f).unwrap();
            buf
        });
        let iters = std::env::var("OCAK_FUZZ_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(500);
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 8) as usize
        };
        for i in 0..iters {
            let mut b = files[i % 2].clone();
            for _ in 0..1 + next() % 4 {
                let at = next() % b.len();
                b[at] = [0, 0xFF, 0x7F, next() as u8][next() % 4];
            }
            if next() % 4 == 0 {
                b.truncate(next() % b.len());
            }
            let t = std::time::Instant::now();
            // A panic fails the test.
            let _ = decode_rgb(&b);
            assert!(t.elapsed().as_secs() < 20, "image {i} took {:?}", t.elapsed());
        }
    }

    fn png_data_url() -> String {
        let img = image::RgbImage::from_fn(40, 24, |x, y| image::Rgb([x as u8 * 5, y as u8 * 9, 7]));
        let mut buf = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png).unwrap();
        format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(buf))
    }

    /// A 16-bit mono WAV of `n` samples at `rate`.
    fn wav(rate: u32, n: usize) -> Vec<u8> {
        let mut b = Vec::new();
        let data = (n * 2) as u32;
        b.extend_from_slice(b"RIFF");
        b.extend_from_slice(&(36 + data).to_le_bytes());
        b.extend_from_slice(b"WAVEfmt ");
        b.extend_from_slice(&16u32.to_le_bytes());
        b.extend_from_slice(&1u16.to_le_bytes());
        b.extend_from_slice(&1u16.to_le_bytes());
        b.extend_from_slice(&rate.to_le_bytes());
        b.extend_from_slice(&(rate * 2).to_le_bytes());
        b.extend_from_slice(&2u16.to_le_bytes());
        b.extend_from_slice(&16u16.to_le_bytes());
        b.extend_from_slice(b"data");
        b.extend_from_slice(&data.to_le_bytes());
        for i in 0..n {
            b.extend_from_slice(&(((i as f32 * 0.05).sin() * 8000.0) as i16).to_le_bytes());
        }
        b
    }

    #[test]
    fn audio_parts_keep_their_place_among_images() {
        let b64 = |b: &[u8]| base64::engine::general_purpose::STANDARD.encode(b);
        let clip = wav(16000, 1600);
        let msgs = vec![json!({"role": "user", "content": [
            {"type": "input_audio", "input_audio": {"data": b64(&clip), "format": "wav"}},
            {"type": "text", "text": "and this picture"},
            {"type": "image_url", "image_url": {"url": png_data_url()}},
        ]})];
        let media = extract_media(&msgs, false).unwrap();
        assert!(matches!(&media[..], [Media::Audio(a), Media::Image(_)] if *a == clip));
        assert_eq!(decode_audio(&clip).unwrap().len(), 1600);
        // 48 kHz is resampled to 16 kHz.
        assert_eq!(decode_audio(&wav(48000, 4800)).unwrap().len(), 1600);
        // The placeholder becomes the Gemma 4 audio marker outside the literal fence, and cannot be forged.
        let spliced = splice_markers(&format!("a{AUDIO_PLACEHOLDER}b"), "gemma4");
        assert!(spliced.contains("<|audio><|audio|><audio|>"));
        assert_eq!(clean_text(&format!("x{AUDIO_PLACEHOLDER}y")), "xy");
    }

    #[test]
    fn rejects_unknown_and_unreadable_audio() {
        let b64 = |b: &[u8]| base64::engine::general_purpose::STANDARD.encode(b);
        let part = |data: String, format: &str| {
            vec![json!({"role": "user", "content": [
            {"type": "input_audio", "input_audio": {"data": data, "format": format}}]})]
        };
        let unknown = extract_media(&part(b64(b"rest"), "wma"), false).err().unwrap();
        assert!(unknown.contains("unsupported audio format"), "{unknown}");
        for f in ["aac", "m4a", "opus", "webm", "AAC"] {
            assert!(extract_media(&part(b64(b"rest"), f), false).is_ok(), "{f}");
        }
        let mut media = extract_media(&part(b64(b"not an audio file at all"), "mp3"), false).unwrap();
        let Media::Audio(fake) = media.remove(0) else {
            panic!("audio part")
        };
        let e = decode_audio(&fake).unwrap_err();
        assert!(e.contains("unreadable audio"), "{e}");
        let long = decode_audio(&wav(16000, 301 * 16000)).unwrap_err();
        assert!(long.contains("300 s"), "{long}");
    }

    #[test]
    fn extracts_and_decodes_openai_and_anthropic_images() {
        let url = png_data_url();
        let b64 = url.split_once(',').unwrap().1.to_string();
        let msgs = vec![
            json!({"role": "user", "content": [
                {"type": "text", "text": "hi"},
                {"type": "image_url", "image_url": {"url": url}},
            ]}),
            json!({"role": "user", "content": [
                {"type": "tool_result", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}}]},
            ]}),
        ];
        let imgs = extract_images(&msgs, false).unwrap();
        assert_eq!(imgs.len(), 2);
        let (rgb, w, h) = decode_rgb(&imgs[0]).unwrap();
        assert_eq!((w, h, rgb.len()), (40, 24, 40 * 24 * 3));
        assert_eq!(&rgb[..3], &[0, 0, 7]);
    }

    /// Structured tool dialects move a message's tool results ahead of its text: the images follow that order.
    #[test]
    fn tool_result_images_come_first_when_results_lead() {
        let a = base64::engine::general_purpose::STANDARD.encode(b"AAAA");
        let b = base64::engine::general_purpose::STANDARD.encode(b"BBBB");
        let img = |d: &str| json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": d}});
        let msgs = vec![json!({"role": "user", "content": [
            img(&a),
            {"type": "tool_result", "tool_use_id": "t1", "content": [img(&b)]},
        ]})];
        assert_eq!(extract_images(&msgs, false).unwrap(), vec![b"AAAA".to_vec(), b"BBBB".to_vec()]);
        assert_eq!(extract_images(&msgs, true).unwrap(), vec![b"BBBB".to_vec(), b"AAAA".to_vec()]);
    }

    #[test]
    fn rejects_remote_urls_bad_data_and_garbage() {
        let remote = vec![json!({"role": "user", "content": [{"type": "image_url", "image_url": {"url": "http://127.0.0.1/x.png"}}]})];
        assert!(extract_images(&remote, false).unwrap_err().contains("data: URLs"));
        let bad = vec![json!({"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,@@@"}}]})];
        assert!(extract_images(&bad, false).is_err());
        assert!(decode_rgb(b"not an image").is_err());
        // A needle of an image is within the pixel cap but its resize intermediates are huge: refused by side length.
        let mut png = Vec::new();
        image::DynamicImage::new_rgb8(1, MAX_SIDE + 1)
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        assert!(png.len() < 1 << 20);
        let e = decode_rgb(&png).unwrap_err();
        assert!(e.contains("on a side"), "{e}");
        let mut ok = Vec::new();
        image::DynamicImage::new_rgb8(1, MAX_SIDE)
            .write_to(&mut std::io::Cursor::new(&mut ok), image::ImageFormat::Png)
            .unwrap();
        assert!(decode_rgb(&ok).is_ok());
    }
}
