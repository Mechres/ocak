//! Text with hidden states in, pieces of audio out. `ocakd` speaks chat replies with it (`ocak-server/src/voice.rs`):
//!
//! ```text
//! let voice = SpeechOutput::load(dir)?;              // once
//! let mut speech = voice.start(Sampling::default())?; // for every reply
//! while let Some((tokens, hidden, last)) = /* the main model's next few tokens */ {
//!     speech.text(&tokens, &hidden, last)?;
//!     while let Some(audio) = speech.next_audio()? {
//!         play(audio);
//!     }
//! }
//! ```

use super::token2wav::{Token2Wav, Token2WavStream};
use super::tts::{Sampling, Talk, Tts};
use super::{bad, SAMPLE_RATE};
use crate::exec::EngineError;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Codes handed on together, a fifth of a second. The sound of a second is made as soon as its codes are there.
const CODES_AT_ONCE: usize = 5;
/// Codes for a second of a live conversation: one more than it takes, so that the sound never runs out.
const LIVE_CODES: usize = 26;

/// The two models and the voice, shared by all speeches.
pub struct SpeechOutput {
    tts: Arc<Tts>,
    sound: Arc<Token2Wav>,
}

/// The file in `dir/tts` that holds the model; with `fast` one in Q8_0, if there is one.
fn tts_file(dir: &Path, fast: bool) -> Result<PathBuf, EngineError> {
    let dir = dir.join("tts");
    let entries = std::fs::read_dir(&dir).map_err(|e| bad(format!("{}: {e}", dir.display())))?;
    let mut files: Vec<PathBuf> = entries
        .filter_map(|e| Some(e.ok()?.path()))
        .filter(|p| {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            name.ends_with(".gguf") && name.contains("-tts-")
        })
        .collect();
    files.sort();
    let small = |p: &PathBuf| p.to_string_lossy().ends_with("-Q8_0.gguf");
    files
        .iter()
        .find(|p| small(p) == fast)
        .or(files.first())
        .cloned()
        .ok_or_else(|| bad(format!("{} has no *-tts-*.gguf", dir.display())))
}

impl SpeechOutput {
    /// Whether `dir` has the files that `load` needs.
    pub fn is_in(dir: &Path) -> bool {
        dir.join("token2wav-gguf/flow_matching.gguf").is_file() && tts_file(dir, false).is_ok()
    }

    /// From a folder with `tts/*-tts-*.gguf` and `token2wav-gguf/*.gguf`, as in the model's repository.
    pub fn load(dir: &Path) -> Result<Self, EngineError> {
        Self::from_files(&tts_file(dir, false)?, &dir.join("token2wav-gguf"), false)
    }

    /// The same with 8-bit matrices, much faster and a little less exact: the flow matching's are made while loading, and
    /// the model that writes the codes is read from `tts/*-tts-Q8_0.gguf` when that file is there (`llama-quantize` makes it
    /// from the F16 one).
    pub fn load_fast(dir: &Path) -> Result<Self, EngineError> {
        Self::from_files(&tts_file(dir, true)?, &dir.join("token2wav-gguf"), true)
    }

    /// `fast`: 8-bit matrices in the flow matching.
    pub fn from_files(tts: &Path, token2wav: &Path, fast: bool) -> Result<Self, EngineError> {
        Ok(Self {
            tts: Arc::new(Tts::load(tts)?),
            sound: Arc::new(Token2Wav::load_as(token2wav, fast)?),
        })
    }

    /// Values of the hidden state that belongs to each text token.
    pub fn hidden_size(&self) -> usize {
        self.tts.hidden_size()
    }

    /// Samples per second of the audio, which has one channel.
    pub fn sample_rate(&self) -> u32 {
        SAMPLE_RATE
    }

    /// A new speech. Several can go on at the same time.
    pub fn start(&self, sampling: Sampling) -> Result<Speech, EngineError> {
        Ok(Speech {
            talk: Talk::new(Arc::clone(&self.tts), sampling)?,
            sound: Token2WavStream::new(Arc::clone(&self.sound)),
            state: State::Waiting,
            last: false,
        })
    }
}

#[derive(Clone, Copy, PartialEq)]
enum State {
    /// For text.
    Waiting,
    Speaking,
    Ended,
}

/// One speech. After an error it has ended.
pub struct Speech {
    talk: Talk,
    sound: Token2WavStream,
    state: State,
    last: bool,
}

impl Speech {
    /// The next tokens of the text, with the main model's hidden states behind them (after its last norm; `hidden_size`
    /// values each, one after another). The model was trained on pieces of about ten tokens. `last`: the text ends with
    /// them, and `tokens` may be empty. The audio of the text before has to be fetched first.
    pub fn text(&mut self, tokens: &[u32], hidden: &[f32], last: bool) -> Result<(), EngineError> {
        match self.state {
            State::Waiting => {}
            State::Speaking => return Err(bad("the audio of the text before is not fetched yet")),
            State::Ended => return Err(bad("this speech has ended")),
        }
        if tokens.is_empty() && !last {
            return Ok(());
        }
        self.talk.text(tokens, hidden, last)?;
        (self.state, self.last) = (State::Speaking, last);
        Ok(())
    }

    /// Computes until some audio is complete: samples between -1 and 1, about a second. `None`: more text is needed, or the
    /// speech is complete. What is left of a piece of text comes with the next one.
    pub fn next_audio(&mut self) -> Result<Option<Vec<f32>>, EngineError> {
        if self.state != State::Speaking {
            return Ok(None);
        }
        self.state = State::Ended;
        loop {
            let mut codes = Vec::with_capacity(CODES_AT_ONCE);
            while codes.len() < CODES_AT_ONCE {
                let Some(c) = self.talk.next_code()? else { break };
                codes.push(c);
            }
            let spoken = codes.len() < CODES_AT_ONCE;
            let mut audio = self.sound.push(&codes)?;
            if spoken && self.last {
                audio.extend(self.sound.finish()?);
                return Ok(Some(audio));
            }
            if spoken {
                self.state = State::Waiting;
                return Ok((!audio.is_empty()).then_some(audio));
            }
            if !audio.is_empty() {
                self.state = State::Speaking;
                return Ok(Some(audio));
            }
        }
    }

    /// The text of a second of a live conversation in, about a second of sound out. `out` gets each piece as soon as it is made,
    /// and whether the speech ends with it. About every 25 seconds there are two pieces, and with `last` there can be many.
    /// The voice keeps the pace: what does not fit into this second is said in the next one, and `last` says all that is left.
    /// `tokens` may be empty.
    pub fn live(&mut self, tokens: &[u32], hidden: &[f32], last: bool, mut out: impl FnMut(Vec<f32>, bool)) -> Result<(), EngineError> {
        if self.state != State::Waiting {
            return Err(bad("this speech has ended"));
        }
        let first = self.talk.n_codes() == 0;
        if first && tokens.is_empty() {
            if last {
                out(Vec::new(), true);
            }
            return Ok(());
        }
        self.state = State::Ended;
        match last {
            true => self.talk.text(tokens, hidden, true)?,
            false => self
                .talk
                .text_with(tokens, hidden, false, if first { 0 } else { LIVE_CODES }, LIVE_CODES)?,
        }
        let mut silent = true;
        loop {
            let mut codes = Vec::with_capacity(CODES_AT_ONCE);
            while codes.len() < CODES_AT_ONCE {
                let Some(c) = self.talk.next_code()? else { break };
                codes.push(c);
            }
            let audio = self.sound.push(&codes)?;
            if !audio.is_empty() {
                silent = false;
                out(audio, false);
            }
            if codes.len() < CODES_AT_ONCE {
                break;
            }
        }
        if last {
            out(self.sound.finish()?, true);
            return Ok(());
        }
        if first && silent {
            let audio = self.sound.push_early()?;
            if !audio.is_empty() {
                out(audio, false);
            }
        }
        self.state = State::Waiting;
        Ok(())
    }

    /// Whether all audio is out.
    pub fn ended(&self) -> bool {
        self.state == State::Ended
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ocak_gguf::GgufFile;
    use std::time::Instant;

    fn var(k: &str) -> String {
        std::env::var(k).unwrap_or_else(|_| panic!("set {k}"))
    }

    /// `OCAK_TEST_MINICPMO_INT8=1`: 8-bit matrices. `OCAK_TEST_MINICPMO_TTS_FILE=<file>`: this model for the codes.
    fn voice() -> SpeechOutput {
        let (dir, fast) = (
            var("OCAK_TEST_MINICPMO_SPEECH"),
            std::env::var_os("OCAK_TEST_MINICPMO_INT8").is_some(),
        );
        let dir = Path::new(&dir);
        let t = Instant::now();
        let voice = match std::env::var("OCAK_TEST_MINICPMO_TTS_FILE") {
            Ok(tts) => SpeechOutput::from_files(Path::new(&tts), &dir.join("token2wav-gguf"), fast),
            Err(_) if fast => SpeechOutput::load_fast(dir),
            Err(_) => SpeechOutput::load(dir),
        }
        .unwrap();
        println!("loaded in {:.2?}", t.elapsed());
        voice
    }

    #[test]
    fn the_smaller_file_is_only_for_the_fast_way() {
        let dir = std::env::temp_dir().join(format!("ocak-tts-file-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("tts")).unwrap();
        let name = |fast| tts_file(&dir, fast).map(|p| p.file_name().unwrap().to_string_lossy().into_owned());
        assert!(name(false).is_err() && name(true).is_err());
        for (add, plain, fast) in [("F16", "F16", "F16"), ("Q8_0", "F16", "Q8_0")] {
            std::fs::write(dir.join(format!("tts/x-tts-{add}.gguf")), b"").unwrap();
            assert_eq!(name(false).unwrap(), format!("x-tts-{plain}.gguf"));
            assert_eq!(name(true).unwrap(), format!("x-tts-{fast}.gguf"));
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Longer texts, five times each, to be written down by a speech recognizer (scripts/minicpmo_speech_check.py):
    /// `OCAK_TEST_MINICPMO_TEXTS=<file with a name and pieces of token numbers in each line> OCAK_TEST_MINICPMO_OUT=<folder>`.
    #[test]
    #[ignore]
    fn reads_longer_texts() {
        let Ok(texts) = std::env::var("OCAK_TEST_MINICPMO_TEXTS") else {
            eprintln!("skipped: no OCAK_TEST_MINICPMO_TEXTS");
            return;
        };
        let (voice, out) = (voice(), std::path::PathBuf::from(var("OCAK_TEST_MINICPMO_OUT")));
        let (mut long, mut took, mut wait) = (0.0, 0.0, 0f32);
        for line in std::fs::read_to_string(texts).unwrap().lines() {
            let (name, pieces) = line.split_once(' ').unwrap();
            let pieces: Vec<Vec<u32>> = pieces
                .split('|')
                .map(|p| p.split_whitespace().map(|t| t.parse().unwrap()).collect())
                .collect();
            for seed in 0..5 {
                let sampling = Sampling {
                    seed,
                    ..Sampling::default()
                };
                let (mut s, mut all, t) = (voice.start(sampling).unwrap(), Vec::new(), Instant::now());
                for (i, p) in pieces.iter().enumerate() {
                    s.text(p, &vec![0.0; p.len() * voice.hidden_size()], i + 1 == pieces.len()).unwrap();
                    while let Some(a) = s.next_audio().unwrap() {
                        if all.is_empty() {
                            wait = wait.max(t.elapsed().as_secs_f32());
                        }
                        all.extend(a);
                    }
                }
                took += t.elapsed().as_secs_f32();
                long += all.len() as f32 / SAMPLE_RATE as f32;
                std::fs::write(out.join(format!("{name}-{seed}.wav")), crate::audio::tts::wav(&all)).unwrap();
            }
        }
        println!(
            "{long:.1} s of speech in {took:.1} s: {:.2} s per second of computing; the first piece after {wait:.2} s at most",
            long / took
        );
    }

    /// 30 seconds of a live conversation: only the last piece may be longer than a second, also where two are made, and nothing
    /// is lost.
    /// `OCAK_TEST_MINICPMO_SPEECH=<folder of the GGUF files>`.
    #[test]
    #[ignore]
    fn live_sound_comes_in_pieces() {
        let voice = voice();
        let (mut s, mut pieces, mut long) = (voice.start(Sampling::default()).unwrap(), Vec::new(), 0);
        for i in 0..30 {
            let tokens = [1000 + 37 * i, 1211 + 37 * i, 1422 + 37 * i];
            let mut n = 0;
            s.live(&tokens, &vec![0.0; 3 * voice.hidden_size()], i == 29, |a, ends| {
                assert!(a.len() <= SAMPLE_RATE as usize || ends, "{} samples at once", a.len());
                assert!(!ends || i == 29);
                (n, long) = (n + 1, long + a.len());
            })
            .unwrap();
            pieces.push(n);
        }
        assert!(
            s.ended() && pieces[1..29].iter().all(|n| (1..=2).contains(n)) && pieces[1..29].contains(&2),
            "{pieces:?}"
        );
        assert_eq!(long, (s.talk.n_codes() + 3) * 960);
    }

    /// Text to audio in pieces, with the text of the reference's fixture. Its random hidden states make the model stop
    /// early, there too; with zeros it says everything. The same seed gives the same speech, others run
    /// beside it, and it has a sensible length. `OCAK_TEST_MINICPMO_WAV=<file>` keeps it to listen to.
    /// `OCAK_TEST_MINICPMO_SPEECH=<folder of the GGUF files> OCAK_TEST_MINICPMO_TTS=<fixture.gguf>`.
    #[test]
    #[ignore]
    fn text_becomes_audio() {
        let f = GgufFile::open(var("OCAK_TEST_MINICPMO_TTS")).unwrap();
        let voice = voice();
        let text: Vec<(Vec<u32>, Vec<f32>)> = (0..)
            .map_while(|i| {
                let t = f.tensor_data(f.tensor(&format!("{i}.tokens"))?);
                let t: Vec<u32> = t.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
                let hidden = vec![0.0; t.len() * voice.hidden_size()];
                Some((t, hidden))
            })
            .collect();
        let speak = |seed: u64| {
            let mut s = voice
                .start(Sampling {
                    seed,
                    ..Sampling::default()
                })
                .unwrap();
            assert!(s.next_audio().unwrap().is_none() && !s.ended());
            let t = Instant::now();
            let (mut all, mut first) = (Vec::new(), None);
            for (i, (tokens, hidden)) in text.iter().enumerate() {
                s.text(tokens, hidden, i + 1 == text.len()).unwrap();
                assert!(s.text(tokens, hidden, false).is_err());
                while let Some(a) = s.next_audio().unwrap() {
                    first.get_or_insert(t.elapsed().as_secs_f32());
                    all.extend(a);
                }
            }
            assert!(s.ended() && s.text(&text[0].0, &text[0].1, true).is_err());
            assert_eq!(all.len(), (s.talk.n_codes() + 3) * 960);
            (all, first.unwrap(), t.elapsed().as_secs_f32())
        };
        let (audio, first, took) = speak(1);
        let long = audio.len() as f32 / SAMPLE_RATE as f32;
        println!(
            "{long:.2} s of speech in {took:.2} s: {:.2} s per second of computing; the first piece after {first:.2} s",
            long / took
        );
        assert!((1.0..15.0).contains(&long) && audio.iter().all(|v| v.abs() <= 1.0));
        let loud = (audio.iter().map(|v| v * v).sum::<f32>() / audio.len() as f32).sqrt();
        assert!(loud > 0.01, "nearly silent: {loud}");
        // The same again, while another one runs.
        let (same, other) = std::thread::scope(|s| {
            let other = s.spawn(|| speak(2).0);
            (speak(1).0, other.join().unwrap())
        });
        assert!(same == audio && other != audio);
        if let Ok(p) = std::env::var("OCAK_TEST_MINICPMO_WAV") {
            std::fs::write(p, crate::audio::tts::wav(&audio)).unwrap();
        }
    }
}
