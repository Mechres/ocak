//! Audio of MiniCPM-o 5.5. `listen` is the input: audio clips in chat messages. The rest is speech output. The text model writes text only; a small second model turns that text, with the hidden
//! states behind it, into speech codes (25 per second), and `token2wav` turns the codes into 24 kHz audio with a ready-made
//! voice. Everything runs on the CPU, piece by piece, so that the speech can start before the text is complete.
//!
//! Checked against OpenBMB's `modeling_minicpmo.py` and the `stepaudio2` package; see docs/history/minicpmo-speech.md.

mod encoder;
mod flow;
mod flow8;
mod int8;
pub mod listen;
mod ops;
pub mod speech;
pub mod token2wav;
pub mod tts;
mod vocoder;

use crate::exec::EngineError;

pub const SAMPLE_RATE: u32 = 24000;
/// Embeddings per second of an audio clip in a chat message.
pub const ROWS_PER_SECOND: usize = 10;
/// Speech codes are smaller than this.
pub const CODES: u32 = 6561;
/// Codes per second of speech.
pub const CODE_RATE: u32 = 25;
/// Channels of the spectrograms, and samples per frame of them.
const MELS: usize = 80;
const SAMPLES: usize = 480;
/// Codes after the current one that the sound depends on.
const AHEAD: usize = 3;

fn bad(m: impl Into<String>) -> EngineError {
    EngineError::Unsupported(format!("speech output: {}", m.into()))
}
