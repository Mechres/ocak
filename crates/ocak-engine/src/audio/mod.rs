//! Audio input: decoding files (`decode`, `resample`), spectrograms (`mel`), the encoders, and the speech-to-text engines
//! behind `asr::AsrEngine`. Gemma 4 (`gemma`) takes audio in chat messages.
pub mod asr;
pub mod cohere;
mod conformer;
pub mod decode;
mod encoder;
pub mod gemma;
#[cfg(feature = "vulkan")]
pub mod gemma_vk;
pub(crate) mod mel;
pub mod parakeet;
pub mod qwen3;
mod resample;
pub mod whisper;
