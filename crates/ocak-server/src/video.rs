//! Video clips in chat messages: one picture per second and the sound track. The system's `ffmpeg` reads the file; a
//! client that has the pictures already sends those instead (the web page does), which needs no `ffmpeg`.
use serde_json::Value;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

/// Most pictures of one video; a longer one is sampled evenly (OpenBMB's `MAX_NUM_FRAMES`).
pub(crate) const MAX_FRAMES: usize = 64;
const MAX_SECONDS: usize = 300;
/// Longest side of a frame. The encoder scales it to about 448x448 pixels.
const MAX_SIDE: usize = 896;
const FFMPEG_TIME: Duration = Duration::from_secs(120);

/// A video part of a request, still encoded.
pub(crate) enum VideoSource {
    /// MP4 / MOV, WebM / Matroska or AVI.
    File(Vec<u8>),
    Frames {
        /// PNG or JPEG files.
        frames: Vec<Vec<u8>>,
        fps: f64,
        /// An audio file, from the time of the first frame.
        sound: Option<Vec<u8>>,
    },
}

pub(crate) struct Video {
    /// Interleaved RGB, width, height.
    pub frames: Vec<(Vec<u8>, usize, usize)>,
    /// When each frame is, in seconds.
    pub times: Vec<f64>,
    /// 16 kHz mono.
    pub sound: Option<Vec<f32>>,
}

/// `{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,.."}}`, or
/// `{"type": "video", "video": ["data:image/jpeg;base64,..", ..], "fps": 1, "audio": <base64 audio file>}`.
pub(crate) fn is_video_part(p: &Value) -> bool {
    matches!(p.get("type").and_then(|t| t.as_str()), Some("video_url" | "video" | "input_video"))
}

pub(crate) fn part_source(p: &Value) -> Result<VideoSource, String> {
    if let Some(list) = p.get("video").and_then(|v| v.as_array()) {
        if list.is_empty() || list.len() > MAX_FRAMES {
            return Err(format!("a video has 1 to {MAX_FRAMES} frames, not {}", list.len()));
        }
        let frames = list
            .iter()
            .map(|f| crate::vision::data_url_bytes(f.as_str().ok_or("video frames are data: URLs of PNG or JPEG pictures")?))
            .collect::<Result<Vec<_>, String>>()?;
        let fps = match p.get("fps") {
            None | Some(Value::Null) => 1.0,
            Some(v) => v
                .as_f64()
                .filter(|f| (0.001..=1000.0).contains(f))
                .ok_or("fps must be a positive number")?,
        };
        let sound = match p.get("audio") {
            None | Some(Value::Null) => None,
            Some(a) => Some(crate::vision::base64_bytes(
                a.as_str().ok_or("the audio of a video is a base64 audio file")?,
            )?),
        };
        return Ok(VideoSource::Frames { frames, fps, sound });
    }
    let url = p
        .pointer("/video_url/url")
        .or_else(|| p.get("video_url"))
        .or_else(|| p.get("video"))
        .and_then(|u| u.as_str())
        .ok_or("video part without a url")?;
    let file = crate::vision::data_url_bytes(url)?;
    container(&file).ok_or("unsupported video format: send MP4, MOV, WebM, Matroska or AVI")?;
    Ok(VideoSource::File(file))
}

impl VideoSource {
    /// Everything that decides the result, for the cache of encoded media.
    pub(crate) fn key_bytes(&self) -> Vec<&[u8]> {
        match self {
            VideoSource::File(b) => vec![b],
            VideoSource::Frames { frames, sound, .. } => frames.iter().chain(sound).map(Vec::as_slice).collect(),
        }
    }

    pub(crate) fn fps(&self) -> f64 {
        match self {
            VideoSource::File(_) => 0.0,
            VideoSource::Frames { fps, .. } => *fps,
        }
    }

    pub(crate) fn decode(&self, with_sound: bool) -> Result<Video, String> {
        match self {
            VideoSource::File(b) => decode_file(b, with_sound),
            VideoSource::Frames { frames, fps, sound } => Ok(Video {
                frames: frames
                    .iter()
                    .map(|f| crate::vision::decode_rgb(f).map(shrink))
                    .collect::<Result<_, _>>()?,
                times: (0..frames.len()).map(|i| i as f64 / fps).collect(),
                sound: match sound.as_ref().filter(|_| with_sound) {
                    Some(s) => Some(crate::vision::decode_audio(s)?),
                    None => None,
                },
            }),
        }
    }
}

/// Brings a big frame down to `MAX_SIDE`, so that all of them fit in memory.
pub(crate) fn shrink((rgb, w, h): (Vec<u8>, usize, usize)) -> (Vec<u8>, usize, usize) {
    let long = w.max(h);
    if long <= MAX_SIDE {
        return (rgb, w, h);
    }
    let side = |x: usize| (x * MAX_SIDE / long).max(1);
    let img = image::RgbImage::from_raw(w as u32, h as u32, rgb).expect("whole picture");
    let small = image::imageops::resize(&img, side(w) as u32, side(h) as u32, image::imageops::FilterType::CatmullRom);
    (small.into_raw(), side(w), side(h))
}

/// The ffmpeg demuxer for a file. Naming it keeps ffmpeg from taking the file for a playlist, which could read other
/// files of this computer.
fn container(b: &[u8]) -> Option<&'static str> {
    match b {
        [_, _, _, _, b'f', b't', b'y', b'p', ..] => Some("mov"),
        // Old QuickTime files have no `ftyp`.
        [_, _, _, _, b'm', b'o', b'o', b'v', ..] | [_, _, _, _, b'w', b'i', b'd', b'e', ..] | [_, _, _, _, b'm', b'd', b'a', b't', ..] => {
            Some("mov")
        }
        [0x1A, 0x45, 0xDF, 0xA3, ..] => Some("matroska"),
        [b'R', b'I', b'F', b'F', _, _, _, _, b'A', b'V', b'I', b' ', ..] => Some("avi"),
        _ => None,
    }
}

/// Deleted when dropped.
struct TempFile(PathBuf);

impl TempFile {
    fn new(bytes: &[u8]) -> std::io::Result<Self> {
        let path = std::env::temp_dir().join(format!("ocak-video-{}", uuid::Uuid::new_v4()));
        let mut o = std::fs::OpenOptions::new();
        o.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
        let mut f = o.open(&path)?;
        let t = Self(path);
        f.write_all(bytes)?;
        Ok(t)
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Runs ffmpeg on `file` and hands its output to `read`. An error when ffmpeg is missing or takes too long; otherwise
/// what `read` returned and what ffmpeg complained about.
fn ffmpeg<T>(file: &Path, format: &str, args: &[&str], read: impl FnOnce(&mut dyn BufRead) -> T) -> Result<(T, String), String> {
    let exe = std::env::var_os("OCAK_FFMPEG")
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| "ffmpeg".into());
    let mut c = Command::new(&exe);
    c.args(["-nostdin", "-hide_banner", "-loglevel", "error", "-threads", "4"])
        .args(["-protocol_whitelist", "file", "-max_pixels", "36000000", "-f", format])
        // One second more than allowed, to notice longer files.
        .args(["-t", &(MAX_SECONDS + 1).to_string(), "-i"])
        .arg(file)
        .args(args)
        .arg("pipe:1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(&mut c, 0x0800_0000); // no console window
    let mut child = c.spawn().map_err(|e| match e.kind() {
        std::io::ErrorKind::NotFound => {
            "reading a video file needs ffmpeg: install it on the computer that runs ocakd (or set OCAK_FFMPEG to the \
             program), or send the frames as pictures"
                .to_string()
        }
        _ => format!("could not start ffmpeg: {e}"),
    })?;
    let (out, mut err) = (child.stdout.take().expect("piped"), child.stderr.take().expect("piped"));
    let errors = std::thread::spawn(move || {
        let mut text = Vec::new();
        let _ = err.by_ref().take(2000).read_to_end(&mut text);
        let _ = std::io::copy(&mut err, &mut std::io::sink());
        String::from_utf8_lossy(&text).trim().to_string()
    });
    // Kills ffmpeg when `read` has all it wants or the time is up; the pipe then ends.
    let (done, wait) = std::sync::mpsc::channel::<()>();
    let guard = std::thread::spawn(move || {
        let late = matches!(wait.recv_timeout(FFMPEG_TIME), Err(std::sync::mpsc::RecvTimeoutError::Timeout));
        let _ = child.kill();
        let _ = child.wait();
        late
    });
    let mut out = BufReader::with_capacity(1 << 20, out);
    let result = read(&mut out);
    drop(out);
    drop(done);
    let late = guard.join().unwrap_or(true);
    let errors = errors.join().unwrap_or_default();
    if late {
        return Err(format!("the video took more than {} s to read", FFMPEG_TIME.as_secs()));
    }
    Ok((result, errors))
}

fn decode_file(bytes: &[u8], with_sound: bool) -> Result<Video, String> {
    let format = container(bytes).ok_or("unsupported video format")?;
    let file = TempFile::new(bytes).map_err(|e| format!("could not store the video: {e}"))?;
    let scale = format!("fps=1,scale=w='min({MAX_SIDE},iw)':h='min({MAX_SIDE},ih)':force_original_aspect_ratio=decrease");
    let video = ["-map", "0:v:0", "-an", "-vf", &scale, "-c:v", "ppm", "-f", "image2pipe"];
    let ((frames, times, seconds), errors) = ffmpeg(&file.0, format, &video, thin_frames)?;
    if frames.is_empty() {
        let why = errors
            .lines()
            .last()
            .unwrap_or("no pictures in it")
            .replace(&*file.0.to_string_lossy(), "file");
        return Err(format!("unreadable video: {why}"));
    }
    let too_long = || format!("videos are limited to {MAX_SECONDS} s");
    if seconds > MAX_SECONDS {
        return Err(too_long());
    }
    let sound = if with_sound {
        // The track starts where the pictures do, silence included.
        let sound = [
            "-map",
            "0:a:0",
            "-vn",
            "-af",
            "aresample=async=1:first_pts=0",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
        ];
        let (pcm, _) = ffmpeg(&file.0, format, &sound, |r| {
            // A little more than allowed, to notice a longer track: one that starts late in the file comes with silence
            // before it, hours of it if the file says so.
            let most = ((MAX_SECONDS + 1) * 16000 + 1) * 4;
            let mut b = Vec::new();
            r.take(most as u64).read_to_end(&mut b).map(|_| b)
        })?;
        let pcm = pcm.map_err(|e| format!("could not read the sound of the video: {e}"))?;
        let pcm: Vec<f32> = pcm.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        if pcm.len() > (MAX_SECONDS + 1) * 16000 {
            return Err(too_long());
        }
        // Nothing comes out for a file without a sound track.
        Some(pcm).filter(|p| !p.is_empty())
    } else {
        None
    };
    Ok(Video { frames, times, sound })
}

type Frames = Vec<(Vec<u8>, usize, usize)>;

/// Reads one picture per second and keeps at most `MAX_FRAMES`, evenly spaced, without holding many more in memory.
/// Returns them with their times and how many there were.
fn thin_frames(r: &mut dyn BufRead) -> (Frames, Vec<f64>, usize) {
    let (mut kept, mut step, mut n) = (Vec::new(), 1usize, 0usize);
    while let Some(f) = read_ppm(r) {
        if n.is_multiple_of(step) {
            kept.push((f, n));
            if kept.len() > 2 * MAX_FRAMES {
                let mut i = 0;
                kept.retain(|_| {
                    i += 1;
                    i % 2 == 1
                });
                step *= 2;
            }
        }
        n += 1;
    }
    let want = kept.len().min(MAX_FRAMES);
    let picks: Vec<usize> = (0..want).map(|i| (2 * i + 1) * kept.len() / (2 * want)).collect();
    let mut i = 0;
    kept.retain(|_| {
        i += 1;
        picks.binary_search(&(i - 1)).is_ok()
    });
    let (frames, at): (Vec<_>, Vec<_>) = kept.into_iter().unzip();
    (frames, at.into_iter().map(|t| t as f64).collect(), n)
}

/// The next binary PPM picture, None at the end or when it is damaged.
fn read_ppm(r: &mut dyn BufRead) -> Option<(Vec<u8>, usize, usize)> {
    let mut word = || -> Option<String> {
        let mut w = String::new();
        loop {
            let mut b = [0u8];
            r.read_exact(&mut b).ok()?;
            match b[0] {
                c if c.is_ascii_whitespace() && w.is_empty() => {}
                c if c.is_ascii_whitespace() => return Some(w),
                c if w.len() < 16 => w.push(c as char),
                _ => return None,
            }
        }
    };
    if word()? != "P6" {
        return None;
    }
    let (w, h): (usize, usize) = (word()?.parse().ok()?, word()?.parse().ok()?);
    if word()? != "255" || w == 0 || h == 0 || w > MAX_SIDE || h > MAX_SIDE {
        return None;
    }
    let mut rgb = vec![0u8; w * h * 3];
    r.read_exact(&mut rgb).ok()?;
    Some((rgb, w, h))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn ppms(n: usize) -> Vec<u8> {
        (0..n)
            .flat_map(|i| [b"P6\n2 1\n255\n".to_vec(), vec![i as u8; 6]].concat())
            .collect()
    }

    #[test]
    fn long_videos_are_thinned_evenly() {
        for n in [0, 1, 5, 64, 65, 128, 129, 200, 257, 300] {
            let (frames, times, seen) = thin_frames(&mut ppms(n).as_slice());
            assert_eq!(seen, n);
            assert_eq!((frames.len(), times.len()), (n.min(MAX_FRAMES), n.min(MAX_FRAMES)), "{n}");
            assert!(frames.iter().zip(&times).all(|(f, &t)| f.0[0] == t as usize as u8));
            let widest = times.windows(2).map(|w| w[1] - w[0]).fold(0.0, f64::max);
            assert!(
                times.windows(2).all(|w| w[0] < w[1]) && widest <= n as f64 / 64.0 * 2.0 + 1.0,
                "{n}: {times:?}"
            );
        }
        // Cut off in the middle of a picture.
        let cut = ppms(3);
        assert_eq!(thin_frames(&mut &cut[..cut.len() - 2]).2, 2);
    }

    #[test]
    fn sources_are_checked() {
        let e = |p: Value| part_source(&p).err().unwrap();
        assert!(e(json!({"type": "video_url", "video_url": {"url": "https://example.com/a.mp4"}})).contains("does not fetch"));
        assert!(e(json!({"type": "video_url", "video_url": {"url": "data:video/mp4;base64,I0VYVE0zVQ=="}})).contains("unsupported video"));
        assert!(e(json!({"type": "video", "video": []})).contains("1 to 64"));
        assert!(e(json!({"type": "video", "video": ["data:image/png;base64,AA=="], "fps": 0})).contains("fps"));
        let ok = part_source(&json!({"type": "video", "video": ["data:image/png;base64,AA=="], "fps": 0.5, "audio": "AAAA"})).unwrap();
        assert_eq!((ok.fps(), ok.key_bytes().len()), (0.5, 2));
    }

    #[test]
    fn playlists_are_not_videos() {
        assert_eq!(container(b"#EXTM3U\nfile:///etc/passwd"), None);
        assert_eq!(container(b"ffconcat version 1.0"), None);
        assert_eq!(container(b"\0\0\0\x20ftypisom"), Some("mov"));
    }

    /// `ffmpeg` makes the clips and reads them.
    #[test]
    fn files_give_a_picture_per_second() {
        if Command::new("ffmpeg").arg("-version").output().is_err() {
            eprintln!("no ffmpeg: skipped");
            return;
        }
        let make = |args: &[&str]| {
            let out = Command::new("ffmpeg")
                .args(["-nostdin", "-loglevel", "error", "-f", "lavfi", "-i"])
                .args(args)
                .arg("pipe:1")
                .output()
                .unwrap();
            assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
            out.stdout
        };
        let (codec, wide) = (["-c:v", "mjpeg", "-f", "matroska"], "testsrc=s=1200x600:r=10:d=4");
        let silent = make(&[&[wide], &codec[..]].concat());
        let v = decode_file(&silent, true).unwrap();
        assert_eq!(v.times, [0.0, 1.0, 2.0, 3.0]);
        assert!(v.frames.iter().all(|f| (f.1, f.2) == (896, 448) && f.0.len() == 896 * 448 * 3));
        assert!(v.sound.is_none());

        let tone = ["-f", "lavfi", "-i", "sine=f=440:d=4", "-c:a", "pcm_s16le"];
        let loud = make(&[&[wide], &tone[..], &codec[..]].concat());
        assert_eq!(decode_file(&loud, true).unwrap().sound.map(|s| s.len().div_ceil(16000)), Some(4));
        assert!(decode_file(&loud, false).unwrap().sound.is_none());

        // Two seconds of sound that start after 11 hours: 2.5 GB with the silence before them, of which little is read.
        let late = ["-itsoffset", "40000", "-f", "lavfi", "-i", "sine=f=440:d=2", "-c:a", "pcm_s16le"];
        let late = make(&[&["testsrc=s=160x120:r=5:d=2"], &late[..], &codec[..]].concat());
        assert!(decode_file(&late, true).err().unwrap().contains("limited to 300 s"));

        let long = make(&[&["color=s=32x32:r=1:d=302"], &codec[..]].concat());
        assert!(decode_file(&long, true).err().unwrap().contains("limited to 300 s"));
        assert!(decode_file(&silent[..200], true).is_err());
    }
}
