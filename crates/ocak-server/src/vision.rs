//! Image input for chat requests: finds the image parts of OpenAI / Anthropic messages, decodes them
//! (base64 `data:` URLs / Anthropic base64 sources only: the server never fetches URLs on a client's behalf)
//! and marks their place in the rendered prompt.
use base64::Engine as _;
use serde_json::Value;

/// What goes where an image is (the layout of llama.cpp `mtmd`); the engine expands the pad token
/// (`ocak_engine::engine::image_pad_token`) to one token per image embedding.
pub(crate) fn image_marker(arch: &str) -> &'static str {
    match arch {
        "gemma4" => "<|image><|image|><image|>",
        "gemma3" => "<start_of_image><image_soft_token><end_of_image>",
        _ => "<|vision_start|><|image_pad|><|vision_end|>",
    }
}
/// Stands for an image in message text until the prompt is rendered. Message text is fenced against special
/// tokens (`LITERAL_OPEN`..`LITERAL_CLOSE`), so the real marker has to be spliced in outside the fence; this
/// private-use character survives the fencing, and is stripped from client text so it cannot be forged.
pub(crate) const IMAGE_PLACEHOLDER: char = '\u{E002}';

/// Replaces the placeholders of a rendered prompt by the real image markers (closing and reopening the
/// literal fence around them).
pub(crate) fn splice_markers(prompt: &str, arch: &str) -> String {
    use ocak_tok::tokenizer::{LITERAL_CLOSE, LITERAL_OPEN};
    prompt.replace(IMAGE_PLACEHOLDER, &format!("{LITERAL_CLOSE}{}{LITERAL_OPEN}", image_marker(arch)))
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
const TOOL_TAGS: [(char, &str); 6] = [
    (TOOL_CALL_OPEN, "<tool_call>"),
    (TOOL_CALL_CLOSE, "</tool_call>"),
    (TOOL_RESPONSE_OPEN, "<tool_response>"),
    (TOOL_RESPONSE_CLOSE, "</tool_response>"),
    (THINK_OPEN, "<think>"),
    (THINK_CLOSE, "</think>"),
];

fn is_placeholder(c: char) -> bool {
    c == IMAGE_PLACEHOLDER || TOOL_TAGS.iter().any(|(p, _)| *p == c)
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

const MAX_IMAGES: usize = 8;
const MAX_ENCODED_BYTES: usize = 32 << 20;
const MAX_PIXELS: u64 = 64 << 20;

pub(crate) fn is_image_part(p: &Value) -> bool {
    matches!(p.get("type").and_then(|t| t.as_str()), Some("image_url" | "image" | "input_image"))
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
            if is_image_part(p) {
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
        if is_image_part(p) {
            out.push(p);
        } else if let Some(inner) = p.get("content") {
            collect(inner, out);
        }
    }
}

/// Encoded images of all messages, in the order their markers appear in the rendered prompt (`tool_results_first`:
/// the Anthropic route with a structured tool dialect, which moves tool results ahead of the message text).
pub(crate) fn extract_images(messages: &[Value], tool_results_first: bool) -> Result<Vec<Vec<u8>>, String> {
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
        return Err(format!("at most {MAX_IMAGES} images per request"));
    }
    parts.into_iter().map(part_bytes).collect()
}

/// Decodes PNG / JPEG into interleaved RGB8 after checking the dimensions, so a small file cannot
/// claim a huge canvas.
pub(crate) fn decode_rgb(bytes: &[u8]) -> Result<(Vec<u8>, usize, usize), String> {
    let reader = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| e.to_string())?;
    let (w, h) = reader.into_dimensions().map_err(|e| format!("unsupported or corrupt image: {e}"))?;
    if w == 0 || h == 0 || w as u64 * h as u64 > MAX_PIXELS {
        return Err(format!("image of {w}x{h} pixels is out of range"));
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

    fn png_data_url() -> String {
        let img = image::RgbImage::from_fn(40, 24, |x, y| image::Rgb([x as u8 * 5, y as u8 * 9, 7]));
        let mut buf = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png).unwrap();
        format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(buf))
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
    }
}
