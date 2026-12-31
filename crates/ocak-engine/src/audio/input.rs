//! The audio encoders of chat models: audio clips in messages become embeddings between the text tokens.

use super::gemma::{GemmaAudioEncoder, GemmaAudioKind};
use super::minicpmo::listen::MiniCpmAudio;
use crate::exec::EngineError;
use crate::vision::VisionEmbeds;
use ocak_gguf::GgufFile;
use std::path::Path;
use std::sync::Arc;

pub enum ChatAudioEncoder {
    /// Gemma 4 on the CPU. The 12B raw-frame embedder always runs there, in well under 0.1 s.
    GemmaCpu(Box<GemmaAudioEncoder>),
    #[cfg(feature = "vulkan")]
    GemmaVk(Box<super::gemma_vk::GemmaAudioVk>),
    MiniCpm(Box<MiniCpmAudio>),
}

impl ChatAudioEncoder {
    /// Whether `g` holds an audio encoder that `load` takes.
    pub fn is_file(g: &GgufFile) -> bool {
        GemmaAudioEncoder::kind_of(g).is_some() || MiniCpmAudio::is_file(g)
    }

    /// None when the file has no audio encoder. With `gpu`, on Vulkan if that works, else on the CPU.
    pub fn load(path: impl AsRef<Path>, gpu: bool) -> Result<Option<Self>, EngineError> {
        let path = path.as_ref();
        let g = Arc::new(GgufFile::open(path).map_err(|e| EngineError::Gguf(e.to_string()))?);
        if MiniCpmAudio::is_file(&g) {
            #[allow(unused_mut)]
            let mut m = MiniCpmAudio::load(path)?;
            #[cfg(feature = "vulkan")]
            if gpu {
                if let Err(e) = m.use_gpu() {
                    eprintln!("ocak: Vulkan audio encoder unavailable ({e}); using the CPU encoder");
                }
            }
            return Ok(Some(Self::MiniCpm(Box::new(m))));
        }
        let Some(kind) = GemmaAudioEncoder::kind_of(&g) else {
            return Ok(None);
        };
        let cpu = GemmaAudioEncoder::from_gguf(Arc::clone(&g))?;
        #[cfg(feature = "vulkan")]
        if gpu && kind == GemmaAudioKind::Conformer {
            match super::gemma_vk::GemmaAudioVk::from_cpu(cpu) {
                Ok(v) => return Ok(Some(Self::GemmaVk(Box::new(v)))),
                Err(e) => {
                    eprintln!("ocak: Vulkan audio encoder unavailable ({e}); using the CPU encoder");
                    return Ok(Some(Self::GemmaCpu(Box::new(GemmaAudioEncoder::from_gguf(g)?))));
                }
            }
        }
        let _ = (gpu, kind);
        Ok(Some(Self::GemmaCpu(Box::new(cpu))))
    }

    /// Encodes 16 kHz mono samples, on the CPU when the GPU has no memory left for this clip.
    pub fn encode(&self, samples: &[f32]) -> Result<VisionEmbeds, EngineError> {
        match self {
            Self::GemmaCpu(e) => e.encode(samples),
            #[cfg(feature = "vulkan")]
            Self::GemmaVk(e) => or_on_cpu(e.encode(samples), || e.cpu().encode(samples)),
            Self::MiniCpm(e) => or_on_cpu(e.encode(samples), || e.encode_on_cpu(samples)),
        }
    }

    pub fn backend_name(&self) -> &'static str {
        match self {
            Self::GemmaCpu(_) => "cpu",
            #[cfg(feature = "vulkan")]
            Self::GemmaVk(_) => "vulkan",
            Self::MiniCpm(e) if e.on_gpu() => "vulkan",
            Self::MiniCpm(_) => "cpu",
        }
    }
}

/// `r`, or what `cpu` returns when the GPU ran out of memory: the chat model may have taken nearly all of it. The next clip
/// tries the GPU again.
fn or_on_cpu<T>(r: Result<T, EngineError>, cpu: impl FnOnce() -> Result<T, EngineError>) -> Result<T, EngineError> {
    match r {
        Err(e) if e.is_out_of_device_memory() => {
            eprintln!("ocak: Vulkan audio encoder unavailable ({e}); using the CPU encoder");
            cpu()
        }
        r => r,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_full_gpu_moves_a_clip_to_the_cpu() {
        let gpu = |m: &str| Err(EngineError::Backend(format!("vulkan error: {m}")));
        assert_eq!(or_on_cpu(gpu("ERROR_OUT_OF_DEVICE_MEMORY"), || Ok(1)).unwrap(), 1);
        // An error of the CPU encoder is not hidden.
        let r = or_on_cpu::<i32>(gpu("ERROR_OUT_OF_DEVICE_MEMORY"), || {
            Err(EngineError::Context("empty audio".into()))
        });
        assert!(matches!(r, Err(EngineError::Context(_))));
        for m in ["ERROR_DEVICE_LOST", "ERROR_OUT_OF_HOST_MEMORY"] {
            let e = or_on_cpu::<i32>(gpu(m), || panic!("{m} went to the CPU")).unwrap_err();
            assert!(e.to_string().contains(m), "{e}");
        }
        assert_eq!(or_on_cpu(Ok(2), || panic!("a good result went to the CPU")).unwrap(), 2);
    }
}
