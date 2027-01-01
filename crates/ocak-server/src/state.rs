//! Shared server state: model catalog, residency (VRAM governor), loaded engines and bridges.
use crate::*;
use ocak_engine::{EngineOptions, NativeEngine};
use ocak_federation::{hip_probe, HipProbe, LlamaBridgeHandle, ManagedLlamaBridge, MergenBridge, StrataBridge};
use ocak_gguf::catalog::{is_encoder_arch, is_speech_arch, is_tts_arch, scan, CatalogEntry};
use ocak_gguf::preset::Presets;
use ocak_sysfs::{
    cpu_info, host_memory, Admission, CpuInfo, GpuDevice, GpuTelemetry, HostMemory, ModelResidencyState, VramBudgetConfig, VramGovernor,
};
use ocak_tok::template::resolve_template;
use serde::Serialize;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Mutex;

pub(crate) struct ActiveNative {
    pub(crate) id: String,
    pub(crate) engine: NativeEngine,
}

pub struct AppState {
    pub cfg: ServerConfig,
    /// The models found in the models directories (replaced by `rescan` after a download).
    catalog: std::sync::RwLock<Arc<Vec<CatalogEntry>>>,
    pub presets: Presets,
    pub vk_devices: Vec<ocak_engine::GpuDeviceInfo>,
    pub hip: HipProbe,
    pub strata: StrataBridge,
    pub mergen: MergenBridge,
    pub llama_bridge: ManagedLlamaBridge,
    pub(crate) governor: Mutex<VramGovernor>,
    pub(crate) load_lock: Mutex<()>,
    pub(crate) native: Mutex<Option<ActiveNative>>,
    pub(crate) asr: Mutex<Option<(String, ocak_engine::audio::asr::AsrEngine)>>,
    /// Text to speech. Runs on the CPU, so it takes nothing from the VRAM budget.
    pub(crate) tts: Mutex<Option<(String, ocak_engine::audio::tts::TtsEngine)>>,
    pub(crate) encoder: Mutex<Option<(String, ocak_engine::text_encoder::TextEncoder)>>,
    /// Loaded Qwen3-VL vision encoder, keyed by the decoder model it belongs to.
    pub(crate) vision: Mutex<Option<(String, Arc<ocak_engine::vision::VisionEncoder>)>>,
    /// Hugging Face downloads started from the web UI.
    pub(crate) downloads: crate::hf::Downloads,
    /// The place for the one live conversation.
    pub(crate) live_seat: Arc<tokio::sync::Semaphore>,
    /// Gemma 4 audio encoder of the model last asked for audio (Vulkan conformer on E2B / E4B, else CPU).
    pub(crate) audio: Mutex<Option<(String, Arc<ocak_engine::audio::input::ChatAudioEncoder>)>>,
    /// The voice of a chat model that speaks. Runs on the CPU.
    pub(crate) voices: crate::voice::Voices,
    /// Recent encoder outputs by image content, so a multi-turn chat does not re-encode the same picture.
    pub(crate) vision_cache: std::sync::Mutex<Vec<(String, Arc<ocak_engine::vision::VisionEmbeds>)>>,
    /// Loaded native model: (id, template family, multi-slot, template opens `<think>` only on
    /// an explicit `enable_thinking: true`).
    pub(crate) active_meta: std::sync::RwLock<Option<(String, ocak_tok::TemplateFamily, bool, bool)>>,
    /// Effective context window of the loaded native model (0 = none), readable without waiting
    /// for the engine lock that the batcher holds during generation.
    /// The loaded model's own Jinja chat template when its family is `TemplateFamily::Jinja`.
    /// Chat template data of every model that was loaded, by model id, kept after the model is unloaded. A request
    /// renders its prompt from the template of the model it asked for, not of whichever model is resident when it
    /// gets to render (another request can swap models in between).
    pub(crate) templates: std::sync::RwLock<HashMap<String, ModelTemplate>>,
    pub(crate) active_max_ctx: AtomicU64,
    pub(crate) batcher: Arc<batch::BatchCoordinator>,
    pub(crate) bridges: Mutex<HashMap<String, LlamaBridgeHandle>>,
    pub(crate) next_bridge_port: AtomicU64,
    pub tokens_generated_total: AtomicU64,
    pub kv_radix_hits_total: AtomicU64,
    pub prompt_tokens_total: AtomicU64,
    pub requests_total: AtomicU64,
    /// Memoized `projector` results per model id (probing opens GGUFs; cleared by `rescan`).
    vision_mmproj_cache: std::sync::Mutex<std::collections::HashMap<String, Projector>>,
    telemetry_cache: std::sync::Mutex<Option<(Instant, Option<GpuTelemetry>, HostMemory, CpuInfo)>>,
    /// Last engine status read while the engine was idle, served while a generation holds it.
    active_status_cache: std::sync::Mutex<Option<ActiveEngineStatus>>,
}

/// What a request needs from a model's chat template: the family, the Jinja template (when the family is Jinja), and
/// whether the template opens a `<think>` block on request.
#[derive(Clone)]
pub(crate) struct ModelTemplate {
    pub(crate) jinja: Option<std::sync::Arc<ocak_tok::template::JinjaTemplate>>,
    pub(crate) opens_think: bool,
    /// The template has a switch that closes the block before the reply.
    pub(crate) can_skip_think: bool,
    /// See `ocak_tok::template::empty_think_block`.
    pub(crate) empty_think_block: bool,
    pub(crate) tool_dialect: Option<crate::tools::ToolDialect>,
    /// See `ToolDialect::call_tokens`.
    pub(crate) call_tokens: Vec<(&'static str, [u32; 2])>,
    /// The context length the model was last loaded with (the engine clamps it to the free VRAM).
    pub(crate) max_ctx: usize,
}

impl ModelTemplate {
    fn of(tok: &ocak_tok::Tokenizer, jinja: Option<std::sync::Arc<ocak_tok::template::JinjaTemplate>>, max_ctx: usize) -> Self {
        let text = tok.chat_template();
        Self {
            jinja,
            opens_think: ocak_tok::template::opens_think_on_request(text),
            can_skip_think: ocak_tok::template::can_skip_think(text),
            empty_think_block: ocak_tok::template::empty_think_block(text),
            tool_dialect: crate::tools::ToolDialect::from_template(text),
            call_tokens: crate::tools::ToolDialect::call_tokens(tok),
            max_ctx,
        }
    }
}

pub(crate) fn resolve_for(
    tok: &ocak_tok::Tokenizer,
) -> (ocak_tok::TemplateFamily, Option<std::sync::Arc<ocak_tok::template::JinjaTemplate>>) {
    let text = |id: Option<u32>| id.and_then(|i| tok.token_text(i)).unwrap_or("").to_string();
    resolve_template(tok.chat_template(), &text(tok.bos()), &text(tok.eos()), tok.add_bos())
}

/// Cache key of one image for one model and size limit.
fn image_key(model: &str, max_tokens: usize, media: &crate::vision::Media) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(model.as_bytes());
    h.update(max_tokens.to_le_bytes());
    match media {
        crate::vision::Media::Image(b) | crate::vision::Media::Audio(b) => h.update(b),
        crate::vision::Media::Video(v) => {
            h.update(v.fps().to_le_bytes());
            for part in v.key_bytes() {
                h.update(part.len().to_le_bytes());
                h.update(part);
            }
        }
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect::<String>()
}

/// The per-model draft-model choice from the preset keys `draft-model` / `draft-tokens`.
///
/// `value`: `None` (key absent: use the environment), `none` / `off` (no draft), a path to a GGUF
/// (relative paths are tried against the models directories), or the id of a catalog model.
/// A draft that cannot be found, or that is the model itself, is switched off with a log message.
pub(crate) fn resolve_draft_choice(
    value: Option<&str>,
    tokens: Option<&str>,
    target: &CatalogEntry,
    catalog: &[CatalogEntry],
    models_dirs: &[std::path::PathBuf],
) -> ocak_engine::DraftChoice {
    use ocak_engine::DraftChoice;
    let Some(v) = value.map(str::trim) else {
        return DraftChoice::FromEnv;
    };
    if v.is_empty() || v.eq_ignore_ascii_case("none") || v.eq_ignore_ascii_case("off") {
        return DraftChoice::Off;
    }
    let as_path = std::path::PathBuf::from(v);
    let path = if as_path.is_file() {
        Some(as_path)
    } else {
        models_dirs.iter().map(|d| d.join(v)).find(|p| p.is_file()).or_else(|| {
            let q = v.trim_end_matches(".gguf");
            catalog
                .iter()
                .find(|e| !e.is_mmproj && (e.id == q || e.id.eq_ignore_ascii_case(q)))
                .map(|e| e.path.clone())
        })
    };
    match path {
        Some(p) if p == target.path => {
            tracing::warn!(model = %target.id, "draft-model is the model itself: draft disabled");
            DraftChoice::Off
        }
        Some(p) => DraftChoice::Model {
            path: p,
            tokens: tokens.and_then(|t| t.trim().parse::<usize>().ok()),
        },
        None => {
            tracing::warn!(model = %target.id, draft = %v, "draft-model not found: draft disabled");
            DraftChoice::Off
        }
    }
}

pub(crate) fn engine_kind_for(e: &CatalogEntry) -> &'static str {
    if is_tts_arch(&e.arch) || is_encoder_arch(&e.arch) {
        "native-cpu"
    } else if ocak_engine::is_native_arch(&e.arch) || is_speech_arch(&e.arch) {
        "native-vulkan"
    } else {
        "bridge-llama"
    }
}

fn speech_cannot_chat(entry: &CatalogEntry) -> String {
    format!(
        "`{}` turns speech into text and cannot chat; send audio to /v1/audio/transcriptions",
        entry.id
    )
}

/// Why a model that is not a chat decoder cannot answer chat requests.
pub(crate) fn not_a_chat_model(entry: &CatalogEntry) -> Option<String> {
    if entry.is_speech() {
        return Some(speech_cannot_chat(entry));
    }
    if entry.is_tts() {
        return Some(format!(
            "`{}` turns text into speech and cannot chat; send text to /v1/audio/speech",
            entry.id
        ));
    }
    if entry.is_reranker {
        return Some(format!("`{}` scores documents and cannot chat; send text to /v1/rerank", entry.id));
    }
    if entry.is_encoder() {
        return Some(format!(
            "`{}` makes embeddings and cannot chat; send text to /v1/embeddings",
            entry.id
        ));
    }
    if entry.is_decision {
        return Some(format!(
            "`{}` answers typed questions and cannot chat; send requests to /v1/systemone",
            entry.id
        ));
    }
    None
}

/// Why a model cannot produce embeddings on `/v1/embeddings`.
pub(crate) fn not_an_embedding_model(entry: &CatalogEntry) -> Option<String> {
    if entry.is_reranker {
        return Some(format!("`{}` scores documents; use /v1/rerank", entry.id));
    }
    if entry.is_decision {
        return Some(format!(
            "`{}` answers typed questions and makes no embeddings; use /v1/systemone",
            entry.id
        ));
    }
    if entry.is_speech() {
        return Some(format!(
            "`{}` turns speech into text and makes no embeddings; use /v1/audio/transcriptions",
            entry.id
        ));
    }
    if entry.is_tts() {
        return Some(format!(
            "`{}` turns text into speech and makes no embeddings; use /v1/audio/speech",
            entry.id
        ));
    }
    None
}

/// See `AppState::live_model`.
#[derive(Clone)]
pub(crate) struct LiveModel {
    pub(crate) entry: CatalogEntry,
    pub(crate) audio: std::path::PathBuf,
    /// The image encoder.
    pub(crate) sight: Option<std::path::PathBuf>,
    pub(crate) voice: Option<std::path::PathBuf>,
}

/// What `probe_vision_mmproj` found for a decoder.
#[derive(Clone, Default)]
struct Projector {
    /// Reads pictures.
    path: Option<std::path::PathBuf>,
    /// Reads audio clips; the same file for Gemma 4.
    audio: Option<std::path::PathBuf>,
    /// A MiniCPM projector: other picture markers than the decoder's architecture has.
    minicpm: bool,
    /// The folder with its speech output.
    voice: Option<std::path::PathBuf>,
    /// Why the projector next to the model is not used.
    skipped: Option<String>,
}

/// `--sleep-idle-seconds` unless set, and what replaces it on an APU running on battery.
const DEFAULT_SLEEP_SECS: u64 = 120;
const BATTERY_SLEEP_SECS: u64 = 30;

impl AppState {
    /// Whether chat messages for `e` may carry pictures or audio clips.
    pub(crate) fn takes_media(&self, e: &CatalogEntry) -> bool {
        let p = self.projector(e);
        p.path.is_some() || p.audio.is_some()
    }

    /// The audio encoder of a model that can hold a live conversation, which the CPU is too slow for.
    fn live_audio(&self, p: Projector) -> Option<std::path::PathBuf> {
        p.audio.filter(|_| p.minicpm && self.cfg.backend != BackendKind::CpuAvx2)
    }

    /// The model for a live conversation, with its audio encoder and its voice: the one called `name`, else (clients send names
    /// of their own) the loaded one, else the first there is.
    pub(crate) fn live_model(&self, name: Option<&str>) -> Result<LiveModel, String> {
        let live = |e: CatalogEntry| {
            let p = self.projector(&e);
            let (voice, sight) = (p.voice.clone(), p.path.clone());
            let audio = self.live_audio(p)?;
            Some(LiveModel {
                entry: e,
                audio,
                sight,
                voice,
            })
        };
        if let Some(e) = name.and_then(|n| self.find_model_exact(n)) {
            let id = e.id.clone();
            return live(e).ok_or_else(|| format!("`{id}` cannot hold a live conversation; MiniCPM-o 5.5 with its audio encoder can"));
        }
        let loaded = self.active_meta.read().unwrap().as_ref().map(|m| m.0.clone());
        let loaded = loaded.and_then(|id| self.find_model_exact(&id)).and_then(live);
        loaded.or_else(|| self.catalog().iter().cloned().find_map(live)).ok_or_else(|| {
            "a live conversation needs MiniCPM-o 5.5 with MiniCPM-o-5_5-audio-F16.gguf next to it, on the Vulkan backend".into()
        })
    }

    /// The architecture whose picture markers go into `e`'s prompts.
    pub(crate) fn marker_arch<'a>(&self, e: &'a CatalogEntry) -> &'a str {
        match self.projector(e).minicpm {
            true => crate::vision::MINICPM,
            false => &e.arch,
        }
    }

    /// The error for pictures sent to a model without image input.
    fn image_unsupported(&self, e: &CatalogEntry) -> String {
        self.projector(e)
            .skipped
            .unwrap_or_else(|| crate::routes::IMAGE_UNSUPPORTED.to_string())
    }

    /// The encoder files of a decoder that the native engine serves with image input (`native_vision` on, a
    /// projector of the model's family, see `probe_vision_mmproj`: `qwen2.5vl_merger` for Qwen2.5-VL, `qwen3vl_merger` for Qwen3-VL / Qwen4, `gemma4v` /
    /// `gemma4uv` for Gemma 4, `gemma3` for Gemma 3, `muse-glimmer[-1.5]` for Muse Glimmer, `inkling2v` for
    /// Inkling-2 / Neutrino-2, `minicpmo5_5` / `minicpmo5` / `minicpmv4_7` for MiniCPM; not the ASR model).
    fn projector(&self, e: &CatalogEntry) -> Projector {
        if !self.cfg.native_vision
            || !matches!(e.arch.as_str(), "qwen2vl" | "qwen3vl" | "qwen4exp" | "qwen35" | "qwen35moe" | "gemma3" | "gemma4" | "muse-glimmer" | "inkling2_loop")
            || e.is_mmproj
            || e.id.to_lowercase().contains("asr")
            // The HIP executors of these have no image path.
            || (self.cfg.backend == BackendKind::Hip && (e.arch.starts_with("qwen35") || matches!(e.arch.as_str(), "qwen2vl" | "inkling2_loop")))
        {
            return Projector::default();
        }
        if let Some(hit) = self.vision_mmproj_cache.lock().unwrap_or_else(|p| p.into_inner()).get(&e.id) {
            return hit.clone();
        }
        let found = self.probe_vision_mmproj(e);
        if let Some(why) = &found.skipped {
            tracing::warn!(model = %e.id, "{why}");
        }
        self.vision_mmproj_cache
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(e.id.clone(), found.clone());
        found
    }

    /// The projector for `e`: one of its family that ends in its embedding width, from the model's own folder, else from
    /// any models folder (e.g. a shared `gemma-mmproj/`), the closest file name first.
    fn probe_vision_mmproj(&self, e: &CatalogEntry) -> Projector {
        use ocak_engine::vision_minicpm::MiniCpmVisionEncoder as MiniCpm;
        let Some(dir) = e.path.parent() else {
            return Projector::default();
        };
        // The projector must end in this model's embedding width (several Qwen-VL projectors can share a folder).
        let model = ocak_gguf::GgufFile::open(&e.path).ok();
        let width = model.as_ref().and_then(|g| g.arch_u64("embedding_length"));
        // MiniCPM-o / MiniCPM-V are Qwen3.5 decoders with a projector of their own: neither takes the other's.
        let minicpm = e.arch.starts_with("qwen35") && model.as_ref().is_some_and(MiniCpm::is_decoder);
        drop(model);
        let catalog = self.catalog();
        let mut cands: Vec<&CatalogEntry> = catalog
            .iter()
            .filter(|m| m.is_mmproj && m.arch == "clip")
            .filter(|m| {
                ocak_gguf::GgufFile::open(&m.path).ok().is_some_and(|g| {
                    let ty = g.get_str("clip.vision.projector_type").or_else(|| g.get_str("clip.projector_type"));
                    if minicpm {
                        return MiniCpm::is_type(ty) && width.is_none_or(|w| MiniCpm::out_width(&g) == Some(w as usize));
                    }
                    let family = match e.arch.as_str() {
                        "gemma4" => matches!(ty, Some("gemma4v" | "gemma4uv")),
                        "gemma3" => ty == Some("gemma3"),
                        "muse-glimmer" => matches!(ty, Some("muse-glimmer" | "muse-glimmer-1.5")),
                        "inkling2_loop" => ty == Some("inkling2v"),
                        "qwen2vl" => ty == Some("qwen2.5vl_merger"),
                        // The same encoder, but only Qwen3-VL takes DeepStack features from it.
                        a => {
                            ty == Some("qwen3vl_merger") && (a == "qwen3vl") == g.tensors.iter().any(|t| t.name.starts_with("v.deepstack"))
                        }
                    };
                    family && width.is_none_or(|w| g.get_u64("clip.vision.projection_dim").is_none_or(|d| d == w))
                })
            })
            .collect();
        // Same folder first, then the most file-name words in common with the model, then the validated F16.
        let words = |s: &str| -> Vec<String> {
            s.to_lowercase()
                .split(|c: char| !c.is_ascii_alphanumeric())
                .filter(|w| !w.is_empty() && *w != "mmproj")
                .map(str::to_string)
                .collect()
        };
        let model_words = words(&e.id);
        let common = |m: &CatalogEntry| words(&m.id).iter().filter(|w| model_words.contains(w)).count();
        cands.sort_by_key(|m| {
            (
                m.path.parent() != Some(dir),
                std::cmp::Reverse(common(m)),
                !m.id.to_lowercase().contains("f16"),
            )
        });
        let path = cands.first().map(|m| m.path.clone());
        // Sizes and formats ("9b", "bf16") say nothing about which model a projector is for.
        let same_name = |m: &CatalogEntry| {
            words(&m.id)
                .iter()
                .any(|w| w.len() >= 4 && w != "bf16" && w.contains(|c: char| c.is_ascii_alphabetic()) && model_words.contains(w))
        };
        // A projector of an unknown type next to the model would otherwise look like one that was not found.
        let skipped = catalog
            .iter()
            .filter(|m| path.is_none() && m.is_mmproj && m.arch == "clip" && m.path.parent() == Some(dir) && same_name(m))
            .find_map(|m| {
                let g = ocak_gguf::GgufFile::open(&m.path).ok()?;
                let ty = g
                    .get_str("clip.vision.projector_type")
                    .or_else(|| g.get_str("clip.projector_type"))?;
                (!ocak_engine::vision::VisionEncoder::knows_type(ty)).then(|| {
                    format!(
                        "{} takes no image input: Ocak does not support the projector type {ty:?} of {} yet",
                        e.id,
                        m.path.file_name().unwrap_or_default().to_string_lossy()
                    )
                })
            });
        let audio = if minicpm {
            // MiniCPM-o's encoder is a file of its own: next to the model, or named like it.
            let named = |m: &CatalogEntry| {
                let id = m.id.to_lowercase();
                id.split_once("-audio").is_some_and(|(p, _)| e.id.to_lowercase().contains(p))
            };
            catalog
                .iter()
                .filter(|m| m.is_mmproj && m.arch == "whisper" && (m.path.parent() == Some(dir) || named(m)))
                .filter(|m| {
                    ocak_gguf::GgufFile::open(&m.path)
                        .ok()
                        .is_some_and(|g| ocak_engine::audio::minicpmo::listen::MiniCpmAudio::file_width(&g).map(|w| w as u64) == width)
                })
                .min_by_key(|m| m.path.parent() != Some(dir))
                .map(|m| m.path.clone())
        } else {
            path.clone().filter(|p| {
                ocak_gguf::GgufFile::open(p)
                    .ok()
                    .is_some_and(|g| ocak_engine::audio::input::ChatAudioEncoder::is_file(&g))
            })
        };
        Projector {
            minicpm: minicpm && (path.is_some() || audio.is_some()),
            voice: Some(dir.to_path_buf()).filter(|d| minicpm && ocak_engine::audio::minicpmo::speech::SpeechOutput::is_in(d)),
            audio,
            path,
            skipped,
        }
    }

    /// What a chat model accepts: text, plus images when it has a vision projector and audio when that projector
    /// carries an audio encoder (Gemma 4 E2B / E4B / 12B) or has one beside it (MiniCPM-o). `voice`: it can speak its replies, `live`:
    /// it can hold a live conversation.
    pub(crate) fn modalities(&self, e: &CatalogEntry) -> Vec<&'static str> {
        if e.is_mmproj {
            return Vec::new();
        }
        if e.is_speech() {
            return vec!["audio"];
        }
        if e.is_tts() {
            return vec!["speech"];
        }
        if e.is_reranker {
            return vec!["rerank"];
        }
        if e.is_decision {
            return vec!["decisions"];
        }
        if e.is_encoder() {
            return vec!["embedding"];
        }
        let mut out = vec!["text"];
        let projector = self.projector(e);
        if projector.path.is_some() {
            out.push("image");
        }
        if projector.audio.is_some() {
            out.push("audio");
        }
        if projector.minicpm && projector.path.is_some() {
            out.push("video");
        }
        if projector.voice.is_some() {
            out.push("voice");
        }
        if self.live_audio(projector).is_some() {
            out.push("live");
        }
        out
    }

    /// The folder with the speech output of `e`.
    pub(crate) fn voice_dir(&self, e: &CatalogEntry) -> Option<std::path::PathBuf> {
        self.projector(e).voice
    }

    pub(crate) fn engine_kind(&self, e: &CatalogEntry) -> &'static str {
        if self.takes_media(e) {
            "native-vulkan"
        } else {
            engine_kind_for(e)
        }
    }

    pub(crate) async fn ensure_vision(
        &self,
        entry: &CatalogEntry,
        mmproj: &std::path::Path,
    ) -> Result<Arc<ocak_engine::vision::VisionEncoder>, String> {
        {
            let slot = self.vision.lock().await;
            if let Some((id, enc)) = slot.as_ref() {
                if *id == entry.id {
                    return Ok(Arc::clone(enc));
                }
            }
        }
        // Loading the encoder allocates device memory: serialize with model loads and sleeps.
        let _load_guard = self.load_lock.lock().await;
        let mut slot = self.vision.lock().await;
        if let Some((id, enc)) = slot.as_ref() {
            if *id == entry.id {
                return Ok(Arc::clone(enc));
            }
        }
        if let Some(old) = slot.take() {
            // Dropping a GPU encoder tears down a device: keep that off the async workers.
            let _ = tokio::task::spawn_blocking(move || drop(old)).await;
        }
        let (path, decoder) = (mmproj.to_path_buf(), entry.path.clone());
        // OCAK_VISION_CPU=1 forces the CPU reference encoder (diagnostic: compare against the Vulkan one).
        let gpu = self.cfg.backend != BackendKind::CpuAvx2 && std::env::var_os("OCAK_VISION_CPU").is_none();
        let enc = tokio::task::spawn_blocking(move || ocak_engine::vision::VisionEncoder::load_for(&path, &decoder, gpu))
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| format!("vision encoder load failed: {e}"))?;
        let enc = Arc::new(enc);
        *slot = Some((entry.id.clone(), Arc::clone(&enc)));
        Ok(enc)
    }

    /// The audio encoder in `mmproj`, None when the file has none.
    pub(crate) async fn ensure_audio(
        &self,
        entry: &CatalogEntry,
        mmproj: &std::path::Path,
    ) -> Result<Option<Arc<ocak_engine::audio::input::ChatAudioEncoder>>, String> {
        {
            let slot = self.audio.lock().await;
            if let Some((id, enc)) = slot.as_ref() {
                if *id == entry.id {
                    return Ok(Some(Arc::clone(enc)));
                }
            }
        }
        // Loading the GPU encoder allocates device memory: serialize with model loads and sleeps.
        let _load_guard = self.load_lock.lock().await;
        let mut slot = self.audio.lock().await;
        if let Some((id, enc)) = slot.as_ref() {
            if *id == entry.id {
                return Ok(Some(Arc::clone(enc)));
            }
        }
        if let Some(old) = slot.take() {
            let _ = tokio::task::spawn_blocking(move || drop(old)).await;
        }
        let path = mmproj.to_path_buf();
        // OCAK_VISION_CPU=1 forces the CPU reference encoders (diagnostic).
        let gpu = self.cfg.backend != BackendKind::CpuAvx2 && std::env::var_os("OCAK_VISION_CPU").is_none();
        let enc = tokio::task::spawn_blocking(move || {
            ocak_engine::audio::input::ChatAudioEncoder::load(&path, gpu).map_err(|e| format!("audio encoder load failed: {e}"))
        })
        .await
        .map_err(|e| e.to_string())??;
        let Some(enc) = enc else { return Ok(None) };
        let enc = Arc::new(enc);
        *slot = Some((entry.id.clone(), Arc::clone(&enc)));
        Ok(Some(enc))
    }

    /// Validates that `entry` accepts the media parts in `messages` and that the encoded media payloads are valid,
    /// before loading (and possibly evicting) a model.
    pub(crate) fn check_media(&self, entry: &CatalogEntry, messages: &[serde_json::Value]) -> Result<(), (axum::http::StatusCode, String)> {
        use axum::http::StatusCode;
        if !crate::routes::has_image_parts(messages) {
            return Ok(());
        }
        if !self.takes_media(entry) {
            return Err((StatusCode::BAD_REQUEST, self.image_unsupported(entry)));
        }
        let sources = crate::vision::extract_media(messages, false).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
        self.media_files(entry, &sources).map(|_| ())
    }

    /// The encoder files that `sources` need: for pictures, for audio clips; a video takes both. An error when the model lacks one.
    #[allow(clippy::type_complexity)]
    fn media_files(
        &self,
        entry: &CatalogEntry,
        sources: &[crate::vision::Media],
    ) -> Result<(Option<std::path::PathBuf>, Option<std::path::PathBuf>), (axum::http::StatusCode, String)> {
        use crate::vision::Media;
        let bad = |e: String| (axum::http::StatusCode::BAD_REQUEST, e);
        let p = self.projector(entry);
        let video = sources.iter().any(|m| matches!(m, Media::Video(_)));
        if video && !(p.minicpm && p.path.is_some()) {
            return Err(bad(match p.minicpm {
                true => self.image_unsupported(entry),
                false => "this model takes no video input".into(),
            }));
        }
        let image = match video || sources.iter().any(|m| matches!(m, Media::Image(_))) {
            true => Some(p.path.ok_or_else(|| bad(self.image_unsupported(entry)))?),
            false => None,
        };
        let audio = match sources.iter().any(|m| matches!(m, Media::Audio(_))) {
            true => Some(p.audio.ok_or_else(|| {
                bad(match p.minicpm {
                    true => "this model takes no audio input: for MiniCPM-o 5.5, put MiniCPM-o-5_5-audio-F16.gguf next to it".into(),
                    false => "this model takes no audio input".into(),
                })
            })?),
            // Without an audio encoder a video is its pictures.
            false => p.audio.filter(|_| video),
        };
        Ok((image, audio))
    }

    /// Decodes the images, audio clips and videos of a chat request and runs the vision / audio encoder on each. The error carries the HTTP
    /// status: 400 for something the client sent, 500 for a failing model.
    pub(crate) async fn prepare_images(
        &self,
        entry: &CatalogEntry,
        messages: &[serde_json::Value],
        tool_results_first: bool,
    ) -> Result<Vec<Arc<ocak_engine::vision::VisionEmbeds>>, (axum::http::StatusCode, String)> {
        use axum::http::StatusCode;
        if !self.takes_media(entry) {
            return Err((StatusCode::BAD_REQUEST, self.image_unsupported(entry)));
        }
        let sources = crate::vision::extract_media(messages, tool_results_first).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
        let (image_file, audio_file) = self.media_files(entry, &sources)?;
        use crate::vision::Media;
        let enc = if let Some(file) = &image_file {
            Some(
                self.ensure_vision(entry, file)
                    .await
                    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?,
            )
        } else {
            None
        };
        let audio_enc = if let Some(file) = &audio_file {
            match self.ensure_audio(entry, file).await {
                Ok(Some(a)) => Some(a),
                Ok(None) => return Err((StatusCode::BAD_REQUEST, "this model takes no audio input".to_string())),
                Err(e) => return Err((StatusCode::INTERNAL_SERVER_ERROR, e)),
            }
        } else {
            None
        };
        if audio_enc.is_none() && sources.iter().any(|m| matches!(m, Media::Video(_))) {
            tracing::warn!(model = %entry.id, "no audio encoder next to this model: the sound of videos is left out");
        }
        let max_tokens = self.cfg.vision_max_tokens;
        let keys: Vec<String> = sources.iter().map(|m| image_key(&entry.id, max_tokens, m)).collect();
        let mut found: Vec<Option<Arc<ocak_engine::vision::VisionEmbeds>>> = {
            let c = self.vision_cache.lock().unwrap_or_else(|e| e.into_inner());
            keys.iter()
                .map(|k| c.iter().find(|(ck, _)| ck == k).map(|(_, v)| Arc::clone(v)))
                .collect()
        };
        let todo: Vec<(usize, Media)> = sources.into_iter().enumerate().filter(|(i, _)| found[*i].is_none()).collect();
        if !todo.is_empty() {
            let lost = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let lost_in = Arc::clone(&lost);
            let encoded: Result<Vec<(usize, Arc<ocak_engine::vision::VisionEmbeds>)>, (StatusCode, String)> =
                tokio::task::spawn_blocking(move || {
                    let bad = |e: String| (StatusCode::BAD_REQUEST, e);
                    let failed = |e: ocak_engine::EngineError| {
                        if e.is_device_lost() {
                            lost_in.store(true, Ordering::Relaxed);
                        }
                        (StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
                    };
                    // A lost device in the audio encoder is not the vision encoder's.
                    let hear = |pcm: &[f32]| {
                        let a = audio_enc.as_ref().expect("audio encoder");
                        a.encode(pcm).map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))
                    };
                    let see = || enc.as_ref().expect("vision encoder");
                    todo.iter()
                        .map(|(i, media)| {
                            let e = match media {
                                Media::Audio(b) => hear(&crate::vision::decode_audio(b).map_err(bad)?)?,
                                Media::Image(b) => {
                                    let (rgb, w, h) = crate::vision::decode_rgb(b).map_err(bad)?;
                                    let picture = see().prepare(&rgb, w, h, max_tokens).map_err(|e| bad(e.to_string()))?;
                                    see().encode_picture(&picture).map_err(failed)?
                                }
                                Media::Video(v) => {
                                    let v = v.decode(audio_enc.is_some()).map_err(bad)?;
                                    let sound = v.sound.as_deref().map(hear).transpose()?;
                                    see().encode_video(&v.frames, &v.times, sound.as_ref()).map_err(failed)?
                                }
                            };
                            Ok((*i, Arc::new(e)))
                        })
                        .collect::<Result<Vec<_>, (StatusCode, String)>>()
                })
                .await
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            if lost.load(Ordering::Relaxed) {
                // The encoder's device is dead: drop it so the next image request loads a fresh one.
                tracing::error!(model = %entry.id, "GPU device lost in the vision encoder; it reloads on the next image request");
                if let Some(old) = self.vision.lock().await.take() {
                    let _ = tokio::task::spawn_blocking(move || drop(old)).await;
                }
            }
            let encoded = encoded?;
            let mut c = self.vision_cache.lock().unwrap_or_else(|e| e.into_inner());
            for (i, emb) in encoded {
                found[i] = Some(Arc::clone(&emb));
                c.retain(|(k, _)| *k != keys[i]);
                c.push((keys[i].clone(), emb));
            }
            // A few recent pictures are enough for a conversation; embeddings of big images are tens of MB.
            while c.len() > 4 {
                c.remove(0);
            }
        }
        Ok(found.into_iter().flatten().collect())
    }

    /// Whether closing `ocakd` saves the loaded model's cache or conversation (`OCAK_KV_CACHE_FILE`).
    pub fn saves_on_close() -> bool {
        std::env::var_os("OCAK_KV_CACHE_FILE").is_some_and(|v| !v.is_empty())
    }

    /// Ends the running replies at their next token, refuses new ones and writes `OCAK_KV_CACHE_FILE`. The evaluation of a
    /// prompt cannot be cut short: when one outlasts the wait, nothing is written and the file stays as it was.
    pub async fn save_on_close(&self) {
        const WAIT: std::time::Duration = std::time::Duration::from_secs(5);
        self.batcher.close();
        let Ok(mut native) = tokio::time::timeout(WAIT, self.native.lock()).await else {
            tracing::warn!("the model is still busy: closing without saving the conversation");
            return;
        };
        if let Some(mut a) = native.take() {
            // The engine goes back in place: its teardown is left to the end of the process, as without a file.
            *native = tokio::task::spawn_blocking(move || {
                a.engine.clear_kv();
                a
            })
            .await
            .ok();
        }
    }

    /// Stops all llama-server bridge processes (called on shutdown: `AppState` itself is kept
    /// alive by background tasks, so the handles' `Drop` would never run).
    pub async fn shutdown(&self) {
        let handles: Vec<_> = self.bridges.lock().await.drain().map(|(_, h)| h).collect();
        let _ = tokio::task::spawn_blocking(move || {
            for mut h in handles {
                h.stop();
            }
        })
        .await;
    }

    pub fn new(cfg: ServerConfig) -> Arc<Self> {
        let catalog = scan(&cfg.models_dirs);
        let presets = Presets::load(&cfg.presets_path);
        let vk_devices = ocak_engine::list_gpu_devices();
        let vram_total = selected_vram_total(&vk_devices, amd_gpu().as_ref(), ocak_engine::preferred_gpu().as_deref());
        let sleep_secs = if cfg.sleep_idle_seconds > 0 {
            cfg.sleep_idle_seconds
        } else {
            presets
                .defaults
                .get("sleep-idle-seconds")
                .and_then(|s| s.parse().ok())
                .unwrap_or(120)
        };
        let gov = VramGovernor::new(VramBudgetConfig {
            vram_total_bytes: vram_total,
            compositor_headroom_bytes: 900 * 1024 * 1024,
            sleep_idle_seconds: sleep_secs,
        });
        let st = Arc::new(Self {
            cfg,
            catalog: std::sync::RwLock::new(Arc::new(catalog)),
            presets,
            vk_devices,
            hip: hip_probe(),
            strata: StrataBridge::probe(),
            mergen: MergenBridge::default(),
            llama_bridge: ManagedLlamaBridge::default(),
            governor: Mutex::new(gov),
            load_lock: Mutex::new(()),
            native: Mutex::new(None),
            asr: Mutex::new(None),
            tts: Mutex::new(None),
            encoder: Mutex::new(None),
            vision: Mutex::new(None),
            live_seat: Arc::new(tokio::sync::Semaphore::new(1)),
            audio: Mutex::new(None),
            voices: Default::default(),
            downloads: Default::default(),
            vision_cache: std::sync::Mutex::new(Vec::new()),
            active_meta: std::sync::RwLock::new(None),
            templates: std::sync::RwLock::new(HashMap::new()),
            active_max_ctx: AtomicU64::new(0),
            batcher: Arc::new(batch::BatchCoordinator::new()),
            bridges: Mutex::new(HashMap::new()),
            next_bridge_port: AtomicU64::new(39100),
            tokens_generated_total: AtomicU64::new(0),
            kv_radix_hits_total: AtomicU64::new(0),
            prompt_tokens_total: AtomicU64::new(0),
            requests_total: AtomicU64::new(0),
            vision_mmproj_cache: std::sync::Mutex::new(Default::default()),
            telemetry_cache: std::sync::Mutex::new(None),
            active_status_cache: std::sync::Mutex::new(None),
        });
        crate::hf::restore(&st);
        st
    }

    pub fn spawn_watchdog(self: &Arc<Self>) {
        let st = Arc::clone(self);
        tokio::spawn(async move {
            let mut iv = tokio::time::interval(Duration::from_secs(1));
            let mut tick: u64 = 0;
            loop {
                iv.tick().await;
                tick = tick.wrapping_add(1);
                if tick.is_multiple_of(2) {
                    let st_bg = Arc::clone(&st);
                    let _ = tokio::task::spawn_blocking(move || {
                        if let Ok(mut guard) = st_bg.native.try_lock() {
                            if let Some(active) = guard.as_mut() {
                                if let Err(e) = active.engine.adapt_memory_pressure() {
                                    tracing::warn!(model = %active.id, error = %e, "ocak: elastic memory adapt failed");
                                }
                            }
                        }
                    })
                    .await;
                }
                let idle = {
                    let g = st.governor.lock().await;
                    // On an APU the model is back in a second or two; a chosen timeout is left alone.
                    let limit =
                        if g.cfg.sleep_idle_seconds == DEFAULT_SLEEP_SECS && ocak_sysfs::on_battery() && ocak_engine::amd_apu_selected() {
                            BATTERY_SLEEP_SECS
                        } else {
                            g.cfg.sleep_idle_seconds
                        };
                    g.idle_candidates_with_limit(Instant::now(), limit)
                };
                for id in idle {
                    // `last_used` is refreshed when a request is admitted and when a generation
                    // ends, so a reply running longer than the idle timeout looks idle. The
                    // batcher holds the engine lock for the whole generation: a busy engine is
                    // not idle, so restart its timer instead of unloading it right after the
                    // reply (which cost the next turn a full reload and the prefix cache).
                    let loaded = st.active_meta.read().unwrap().as_ref().map(|m| m.0.clone());
                    if loaded.as_deref() == Some(id.as_str()) && st.native.try_lock().is_err() {
                        st.governor.lock().await.touch(&id, Instant::now());
                        continue;
                    }
                    tracing::info!(model = %id, "idle timeout reached -> WarmSleep (releasing GPU)");
                    st.sleep_model(&id).await;
                }
            }
        });
    }

    /// A snapshot of the model catalog.
    pub fn catalog(&self) -> Arc<Vec<CatalogEntry>> {
        Arc::clone(&self.catalog.read().unwrap_or_else(|e| e.into_inner()))
    }

    /// Scans the models directories again (after a download) and forgets the per-model projector lookups.
    pub fn rescan(&self) -> usize {
        let fresh = scan(&self.cfg.models_dirs);
        let n = fresh.len();
        *self.catalog.write().unwrap_or_else(|e| e.into_inner()) = Arc::new(fresh);
        self.vision_mmproj_cache.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.warn_alias_conflicts();
        n
    }

    /// The preset aliases of a model; a projector has none.
    fn preset_aliases(&self, e: &CatalogEntry) -> std::collections::BTreeSet<&str> {
        if e.is_mmproj {
            Default::default()
        } else {
            self.presets.aliases(&e.id)
        }
    }

    /// The context window to ask for: `--max-ctx`, then the preset's `ctx-size` (`0`: the training context), then the
    /// default. For a model that is not in the catalog, `id` is empty and only `[*]` applies.
    pub(crate) fn requested_ctx(&self, id: &str, n_ctx_train: u64) -> usize {
        if let Some(n) = self.cfg.max_ctx {
            return n;
        }
        let Some(v) = self.presets.ctx_size(id) else {
            return crate::DEFAULT_MAX_CTX;
        };
        match v.parse::<usize>() {
            Ok(0) if n_ctx_train > 0 => n_ctx_train as usize,
            Ok(0) => crate::DEFAULT_MAX_CTX,
            Ok(n) => n,
            Err(_) => {
                tracing::warn!(model = id, value = v, "ignoring an invalid ctx-size in the preset file");
                crate::DEFAULT_MAX_CTX
            }
        }
    }

    /// One message per alias that is already the id or an alias of another model. That model keeps the name.
    pub(crate) fn alias_conflicts(&self) -> Vec<String> {
        let mut ignored = std::collections::BTreeMap::<_, (String, Vec<String>)>::new();
        for e in self.catalog().iter() {
            for alias in self.preset_aliases(e) {
                if let Some(other) = self.find_model(alias).filter(|m| m.id != e.id) {
                    ignored
                        .entry(alias.to_string())
                        .or_insert((other.id, Vec::new()))
                        .1
                        .push(e.id.clone());
                }
            }
        }
        ignored
            .into_iter()
            .map(|(alias, (id, models))| format!("alias '{alias}' stands for model '{id}', ignored for '{}'", models.join("', '")))
            .collect()
    }

    pub fn warn_alias_conflicts(&self) {
        for c in self.alias_conflicts() {
            tracing::warn!("{c}");
        }
    }

    /// The aliases that lead to this model, without those another model has.
    fn aliases_of(&self, e: &CatalogEntry) -> Vec<String> {
        let leads_here = |a: &&str| self.find_model(a).is_some_and(|m| m.id == e.id);
        self.preset_aliases(e).into_iter().filter(leads_here).map(String::from).collect()
    }

    /// Looks a model up by id or path, then by preset alias, then by its id in any case, then by a part of its id.
    pub fn find_model(&self, id: &str) -> Option<CatalogEntry> {
        let clean = id.trim_end_matches(".gguf");
        // An empty name would match every model in the substring fallback below.
        if clean.is_empty() {
            return None;
        }
        let catalog = self.catalog();
        let models = || catalog.iter().filter(|e| !e.is_mmproj);
        models()
            .find(|e| e.id == clean || e.path.as_os_str() == id)
            .or_else(|| models().find(|e| self.preset_aliases(e).contains(id)))
            .or_else(|| models().find(|e| e.id.eq_ignore_ascii_case(clean)))
            .or_else(|| {
                // Substring fallback: lowercase the query once, not per catalog entry.
                let q = clean.to_lowercase();
                let hit = |e: &&CatalogEntry| e.id.to_lowercase().contains(&q);
                // A part of a name means a chat model when there is one.
                models()
                    .filter(|e| !e.is_speech() && !is_tts_arch(&e.arch) && !is_encoder_arch(&e.arch) && !e.is_reranker && !e.is_decision)
                    .find(hit)
                    .or_else(|| models().find(hit))
            })
            .cloned()
    }

    /// Like `find_model`, but only by the exact id or an alias: a part of a name must not load or unload a model.
    pub(crate) fn find_model_exact(&self, name: &str) -> Option<CatalogEntry> {
        self.find_model(name)
            .filter(|e| !e.is_mmproj && (e.id == name || self.preset_aliases(e).contains(name)))
    }

    /// Puts `id` to warm sleep. Serialized with model loads; callers already holding `load_lock`
    /// (the `ensure_*` paths) use `sleep_model_locked` instead.
    pub async fn sleep_model(&self, id: &str) {
        let _load_guard = self.load_lock.lock().await;
        self.sleep_model_locked(id).await;
    }

    pub(crate) async fn sleep_model_locked(&self, id: &str) {
        let mut unloaded = false;
        {
            let mut nat = self.native.lock().await;
            if nat.as_ref().map(|a| a.id.as_str()) == Some(id) {
                // Before the first await: when the client leaves, this future is dropped there, and a model that is gone
                // must not look loaded to `ensure_native`.
                *self.active_meta.write().unwrap() = None;
                self.active_max_ctx.store(0, Ordering::Relaxed);
                *self.active_status_cache.lock().unwrap_or_else(|e| e.into_inner()) = None;
                // Persisting the prefix cache (GPU reads, compression, disk) and tearing the device
                // down take seconds: do it on a blocking thread so the async runtime keeps serving
                // other requests. The lock stays held so no model loads while this one is still
                // releasing VRAM.
                if let Some(mut a) = nat.take() {
                    let _ = tokio::task::spawn_blocking(move || {
                        a.engine.clear_kv(); // persists the compressed prefix cache when configured
                        drop(a); // Drop VkExec -> vkDestroyDevice -> releases RX 6700 XT clocks
                    })
                    .await;
                    unloaded = true;
                }
            }
        }
        {
            let mut asr = self.asr.lock().await;
            if asr.as_ref().map(|(aid, _)| aid.as_str()) == Some(id) {
                if let Some(old) = asr.take() {
                    let _ = tokio::task::spawn_blocking(move || drop(old)).await;
                    unloaded = true;
                }
            }
        }
        {
            let mut tts = self.tts.lock().await;
            if tts.as_ref().map(|(tid, _)| tid.as_str()) == Some(id) {
                *tts = None;
                unloaded = true;
            }
        }
        {
            let mut enc = self.encoder.lock().await;
            if enc.as_ref().map(|(eid, _)| eid.as_str()) == Some(id) {
                *enc = None;
                unloaded = true;
            }
        }
        {
            let mut aud = self.audio.lock().await;
            if aud.as_ref().map(|(aid, _)| aid.as_str()) == Some(id) {
                if let Some(old) = aud.take() {
                    let _ = tokio::task::spawn_blocking(move || drop(old)).await;
                    unloaded = true;
                }
            }
        }
        unloaded |= self.voices.drop_loaded(Some(id)).await;
        {
            // A sleeping model must not keep its vision encoder's VRAM.
            let mut vis = self.vision.lock().await;
            if vis.as_ref().map(|(vid, _)| vid.as_str()) == Some(id) {
                if let Some(old) = vis.take() {
                    let _ = tokio::task::spawn_blocking(move || drop(old)).await;
                    unloaded = true;
                }
            }
        }
        if unloaded {
            // Return freed glibc per-thread arena pages to the OS after model teardown so
            // repeated model swaps do not retain multi-GB fragmented RSS.
            trim_glibc_heap().await;
        }
        let handle = self.bridges.lock().await.remove(id);
        if let Some(mut h) = handle {
            let _ = tokio::task::spawn_blocking(move || h.stop()).await;
        }
        let mut g = self.governor.lock().await;
        g.set_state(id, 0, ModelResidencyState::WarmSleep, Instant::now());
    }

    /// On an APU (unified memory), the usable budget fluctuates with other desktop apps' RAM usage.
    /// Refresh `vram_total_bytes` to `min(effective_total, host_available + resident)` before planning evictions.
    fn refresh_uma_budget(&self, g: &mut VramGovernor) {
        let Some(gpu) = amd_gpu() else { return };
        let t = gpu.telemetry();
        if !t.is_apu() || !ocak_engine::amd_apu_selected() {
            return;
        }
        let host = ocak_sysfs::amdgpu::host_memory().available_bytes;
        if host > 0 {
            g.cfg.vram_total_bytes = t.effective_total_bytes().min(host.saturating_add(g.resident_bytes()));
        }
    }

    pub async fn ensure_asr(&self, entry: &CatalogEntry, mmproj: Option<&std::path::Path>) -> Result<(), String> {
        {
            let asr = self.asr.lock().await;
            if asr.as_ref().map(|(aid, _)| aid.as_str()) == Some(entry.id.as_str()) {
                self.governor.lock().await.touch(&entry.id, Instant::now());
                return Ok(());
            }
        }
        let _load_guard = self.load_lock.lock().await;
        {
            let asr = self.asr.lock().await;
            if asr.as_ref().map(|(aid, _)| aid.as_str()) == Some(entry.id.as_str()) {
                self.governor.lock().await.touch(&entry.id, Instant::now());
                return Ok(());
            }
        }
        let mm_size = mmproj.and_then(|p| std::fs::metadata(p).ok()).map_or(0, |m| m.len());
        let est = entry.size_bytes + mm_size + 512 * 1024 * 1024;
        let evict = {
            let mut g = self.governor.lock().await;
            self.refresh_uma_budget(&mut g);
            match g.plan(est) {
                Admission::Fits => Vec::new(),
                Admission::EvictFirst(v) => v,
                Admission::TooLarge => Vec::new(),
            }
        };
        for old in evict {
            self.sleep_model_locked(&old).await;
        }
        let old_asr = self.asr.lock().await.take();
        if let Some((old_id, old)) = old_asr {
            // Drop off the async worker and release the old model's governor charge.
            let _ = tokio::task::spawn_blocking(move || drop(old)).await;
            self.governor
                .lock()
                .await
                .set_state(&old_id, 0, ModelResidencyState::WarmSleep, Instant::now());
        }
        self.governor
            .lock()
            .await
            .set_state(&entry.id, est, ModelResidencyState::Loading, Instant::now());
        let model_path = entry.path.clone();
        let mmproj_owned = mmproj.map(|p| p.to_path_buf());
        let backend = self.cfg.backend;
        let res =
            tokio::task::spawn_blocking(move || ocak_engine::audio::asr::AsrEngine::load(&model_path, mmproj_owned.as_deref(), backend))
                .await
                .map_err(|e| format!("join error: {e}"))
                .and_then(|r| r.map_err(|e| format!("ASR load failed: {e}")));
        let eng = match res {
            Ok(e) => e,
            Err(e) => {
                // Do not keep the estimate reserved for a model that never loaded.
                self.governor
                    .lock()
                    .await
                    .set_state(&entry.id, 0, ModelResidencyState::ColdCatalog, Instant::now());
                return Err(e);
            }
        };
        *self.asr.lock().await = Some((entry.id.clone(), eng));
        self.governor
            .lock()
            .await
            .set_state(&entry.id, est, ModelResidencyState::ActiveGpu, Instant::now());
        Ok(())
    }

    /// Whether the loaded model `id`'s chat template opens a `<think>` block only when thinking
    /// is explicitly requested (Qwen3.5 style), so the prompt must do it for `enable_thinking: true`.
    pub(crate) fn template_opens_think(&self, id: &str) -> bool {
        self.templates.read().unwrap().get(id).is_some_and(|t| t.opens_think)
    }

    /// Whether the chat template of model `id` can close the `<think>` block before the reply (`enable_thinking: false`).
    pub(crate) fn template_can_skip_think(&self, id: &str) -> bool {
        self.templates.read().unwrap().get(id).is_some_and(|t| t.can_skip_think)
    }

    /// Whether model `id` reasons when a request does not say.
    pub(crate) fn thinks_by_default(&self, id: &str) -> bool {
        let templates = self.templates.read().unwrap();
        let jinja = templates.get(id).and_then(|t| t.jinja.as_ref());
        jinja.is_none_or(|j| j.thinks_by_default())
    }

    /// Tool-calling dialect of model `id`: template-detected dialect first, then architecture/family fallback.
    pub(crate) fn tool_dialect_for(&self, id: &str, fam: ocak_tok::TemplateFamily, arch: &str) -> crate::tools::ToolDialect {
        self.templates
            .read()
            .unwrap()
            .get(id)
            .and_then(|t| t.tool_dialect)
            .unwrap_or_else(|| crate::tools::ToolDialect::for_model(fam, arch))
    }

    /// The tokens around the tool calls of model `id`, if its vocabulary has them (see `call_guard`).
    pub(crate) fn call_tokens_for(&self, id: &str, dialect: crate::tools::ToolDialect) -> Option<[u32; 2]> {
        let (open, _) = dialect.call_tags()?;
        let templates = self.templates.read().unwrap();
        let found = templates.get(id)?.call_tokens.iter().find(|(tag, _)| *tag == open);
        found.map(|&(_, tokens)| tokens)
    }

    /// The context length `id` was last loaded with, or 0 when it never was. Per model, unlike `active_max_ctx`, which
    /// a request for another model can change between this model's load and its use.
    pub(crate) fn max_ctx_of(&self, id: &str) -> usize {
        self.templates.read().unwrap().get(id).map_or(0, |t| t.max_ctx)
    }

    /// The GPU device was lost (driver reset): drop the loaded engine so the next request reloads
    /// the model on a fresh device instead of failing forever. Called from the batcher thread. True when the GPU had run
    /// out of host memory: the next load leaves more of it free.
    pub(crate) fn forget_native_after_device_loss(&self, guard: &mut Option<ActiveNative>, id: &str) -> bool {
        tracing::error!(model = %id, "GPU device lost; unloading the model, it reloads on the next request");
        let was_short = ocak_engine::gpu_mem::note_device_lost(); // reads the memory use, so before the engine is dropped
        *guard = None;
        *self.active_meta.write().unwrap() = None;
        self.active_max_ctx.store(0, Ordering::Relaxed);
        self.governor
            .blocking_lock()
            .set_state(id, 0, ModelResidencyState::ColdCatalog, Instant::now());
        was_short
    }

    /// The template family of a model that need not be loaded; its template is ready for `render_prompt` then.
    pub(crate) fn template_of(&self, id: &str, tok: &ocak_tok::Tokenizer) -> ocak_tok::TemplateFamily {
        let (fam, jinja) = resolve_for(tok);
        let mut all = self.templates.write().unwrap();
        all.entry(id.to_string()).or_insert_with(|| ModelTemplate::of(tok, jinja, 0));
        fam
    }

    /// Renders `msgs` with the loaded model's chat template.
    pub(crate) fn render_prompt(
        &self,
        model_id: &str,
        fam: ocak_tok::TemplateFamily,
        msgs: &[ocak_tok::ChatMessage],
        enable_thinking: bool,
    ) -> String {
        self.render_prompt_effort(model_id, fam, msgs, enable_thinking, None)
    }

    /// `render_prompt` with a `reasoning_effort` (`xhigh`/`high`/`low`/`off`) for templates that read one.
    pub(crate) fn render_prompt_effort(
        &self,
        model_id: &str,
        fam: ocak_tok::TemplateFamily,
        msgs: &[ocak_tok::ChatMessage],
        enable_thinking: bool,
        effort: Option<&str>,
    ) -> String {
        let (jinja, block) = match self.templates.read().unwrap().get(model_id) {
            Some(t) => (t.jinja.clone(), t.empty_think_block),
            None => (None, true),
        };
        let enable_thinking = enable_thinking || fam == ocak_tok::TemplateFamily::ChatMl && !block;
        ocak_tok::template::render_resolved_effort(fam, jinja.as_deref(), msgs, true, enable_thinking, effort)
    }

    /// Runs `f` with the text-to-speech model, loaded if it is not. Blocks: call it off the async workers.
    pub(crate) fn with_tts<T>(
        &self,
        entry: &CatalogEntry,
        f: impl FnOnce(&mut ocak_engine::audio::tts::TtsEngine) -> Result<T, String>,
    ) -> Result<T, String> {
        let load = |e: &CatalogEntry| ocak_engine::audio::tts::TtsEngine::load(&e.path, None);
        self.with_cpu_model(&self.tts, entry, load, f)
    }

    /// Runs `f` with the text encoder (embeddings or scores), loaded if it is not. Blocks: call it off the async workers.
    pub(crate) fn with_encoder<T>(
        &self,
        entry: &CatalogEntry,
        f: impl FnOnce(&mut ocak_engine::text_encoder::TextEncoder) -> Result<T, String>,
    ) -> Result<T, String> {
        let load = |e: &CatalogEntry| ocak_engine::text_encoder::TextEncoder::load(&e.path);
        self.with_cpu_model(&self.encoder, entry, load, f)
    }

    fn with_cpu_model<M, T>(
        &self,
        slot: &Mutex<Option<(String, M)>>,
        entry: &CatalogEntry,
        load: impl FnOnce(&CatalogEntry) -> Result<M, ocak_engine::EngineError>,
        f: impl FnOnce(&mut M) -> Result<T, String>,
    ) -> Result<T, String> {
        let mut slot = slot.blocking_lock();
        let state = |id: &str, s| self.governor.blocking_lock().set_state(id, 0, s, Instant::now());
        if slot.as_ref().map(|(id, _)| id.as_str()) != Some(entry.id.as_str()) {
            if let Some((old, _)) = slot.take() {
                state(&old, ModelResidencyState::WarmSleep);
            }
            let model = load(entry).map_err(|e| e.to_string())?;
            state(&entry.id, ModelResidencyState::ActiveGpu);
            *slot = Some((entry.id.clone(), model));
        }
        let (_, model) = slot.as_mut().ok_or("the model is not loaded")?;
        let out = f(model);
        self.governor.blocking_lock().touch(&entry.id, Instant::now());
        out
    }

    /// Runs `f` with the loaded native engine, when that is `id`. Blocks: call it off the async workers.
    pub(crate) fn with_native_blocking<T>(
        &self,
        id: &str,
        f: impl FnOnce(&mut NativeEngine) -> Result<T, ocak_engine::EngineError>,
    ) -> Result<T, String> {
        let mut guard = self.native.blocking_lock();
        let Some(active) = guard.as_mut() else {
            return Err("native engine unloaded before request ran".to_string());
        };
        if active.id != id {
            return Err(format!("model mismatch: requested '{id}' but '{}' is loaded", active.id));
        }
        let out = f(&mut active.engine).map_err(|e| {
            if e.is_device_lost() {
                self.forget_native_after_device_loss(&mut guard, id);
            }
            e.to_string()
        });
        self.governor.blocking_lock().touch(id, Instant::now());
        out
    }

    pub async fn ensure_native(self: &Arc<Self>, entry: &CatalogEntry) -> Result<(ocak_tok::TemplateFamily, bool), String> {
        if entry.is_speech() {
            return Err(speech_cannot_chat(entry));
        }
        // Fast lock-free check so concurrent requests can join the continuous batcher immediately!
        let fast = self.active_meta.read().unwrap().clone();
        if let Some((id, fam, multi, _)) = fast {
            if id == entry.id {
                if let Ok(mut g) = self.governor.try_lock() {
                    g.touch(&entry.id, Instant::now());
                }
                return Ok((fam, multi));
            }
        }
        // In a task of its own: a client that leaves must not stop a switch halfway, with the next load starting beside it.
        let (st, entry) = (self.clone(), entry.clone());
        tokio::spawn(async move { st.load_native(&entry).await })
            .await
            .map_err(|e| e.to_string())?
    }

    async fn load_native(&self, entry: &CatalogEntry) -> Result<(ocak_tok::TemplateFamily, bool), String> {
        // Serialize model loads so two cold requests never double-load and OOM VRAM
        let _load_guard = self.load_lock.lock().await;
        let cached = self.active_meta.read().unwrap().clone();
        if let Some((id, fam, multi, _)) = cached {
            if id == entry.id {
                self.governor.lock().await.touch(&entry.id, Instant::now());
                return Ok((fam, multi));
            }
        }
        {
            let nat = self.native.lock().await;
            if let Some(a) = nat.as_ref() {
                if a.id == entry.id {
                    let (fam, jinja) = resolve_for(&a.engine.tokenizer);
                    let multi = a.engine.supports_multi_slot();
                    let template = ModelTemplate::of(&a.engine.tokenizer, jinja, a.engine.max_ctx());
                    let opens = template.opens_think;
                    self.templates.write().unwrap().insert(entry.id.clone(), template);
                    self.active_max_ctx.store(a.engine.max_ctx() as u64, Ordering::Relaxed);
                    *self.active_meta.write().unwrap() = Some((entry.id.clone(), fam, multi, opens));
                    self.governor.lock().await.touch(&entry.id, Instant::now());
                    return Ok((fam, multi));
                }
            }
        }
        let draft = resolve_draft_choice(
            self.presets.get(&entry.id, "draft-model"),
            self.presets.get(&entry.id, "draft-tokens"),
            entry,
            &self.catalog(),
            &self.cfg.models_dirs,
        );
        // A draft model takes VRAM of its own: count it when planning evictions.
        let draft_bytes = match &draft {
            ocak_engine::DraftChoice::Model { path, .. } => std::fs::metadata(path).map(|m| m.len()).unwrap_or(0),
            _ => 0,
        };
        let est = entry.size_bytes + draft_bytes + 512 * 1024 * 1024;
        let evict = {
            let mut g = self.governor.lock().await;
            self.refresh_uma_budget(&mut g);
            match g.plan(est) {
                Admission::Fits => Vec::new(),
                Admission::EvictFirst(v) => v,
                Admission::TooLarge => Vec::new(), // allow GTT spillover on Vulkan
            }
        };
        for old in evict {
            self.sleep_model_locked(&old).await;
        }
        // Release the previous native model through the sleep path so its governor charge is cleared
        // and its prefix cache persisted, even when the plan said the new model fits alongside it.
        let old_id = self.native.lock().await.as_ref().map(|a| a.id.clone());
        if let Some(old) = old_id {
            self.sleep_model_locked(&old).await;
        }
        *self.active_meta.write().unwrap() = None;
        self.governor
            .lock()
            .await
            .set_state(&entry.id, est, ModelResidencyState::Loading, Instant::now());

        let path = entry.path.clone();
        // Room for two full-length contexts on discrete/large-RAM hosts (prefix cache + concurrent slots).
        // On <= 16 GiB APUs or <= 4 GiB discrete GPUs, default to one full context (+ 16 pages) to avoid reserving
        // ~1.4-2.6 GiB of unified RAM or ~720 MiB of scarce VRAM upfront for a second unused context.
        let low_ram_uma = amd_gpu().is_some_and(|g| g.telemetry().is_apu())
            && ocak_engine::amd_apu_selected()
            && ocak_sysfs::amdgpu::host_memory().total_bytes <= (16u64 << 30);
        let low_vram_discrete = ocak_engine::resolve_gpu_index(&self.vk_devices, ocak_engine::preferred_gpu().as_deref())
            .ok()
            .and_then(|i| self.vk_devices.iter().find(|d| d.index == i))
            .is_some_and(|d| d.discrete && d.vram_bytes > 0 && d.vram_bytes <= (4u64 << 30));
        let max_ctx = self.requested_ctx(&entry.id, entry.n_ctx_train);
        let default_kv_pages = default_kv_pages(max_ctx, low_ram_uma, low_vram_discrete);
        let kv_pages = self.cfg.kv_pages.unwrap_or(default_kv_pages);
        let opts = EngineOptions {
            backend: self.cfg.backend,
            max_ctx,
            kv_pages,
        };
        let res = tokio::task::spawn_blocking(move || NativeEngine::load_with_draft(&path, opts, draft))
            .await
            .map_err(|e| e.to_string())
            .and_then(|r| r.map_err(|e| e.to_string()));
        let eng = match res {
            Ok(e) => e,
            Err(e) => {
                // Do not keep the estimate reserved for a model that never loaded.
                self.governor
                    .lock()
                    .await
                    .set_state(&entry.id, 0, ModelResidencyState::ColdCatalog, Instant::now());
                return Err(e);
            }
        };
        let vram = eng.estimated_vram_bytes();
        let (fam, jinja) = resolve_for(&eng.tokenizer);
        let template = ModelTemplate::of(&eng.tokenizer, jinja, eng.max_ctx());
        let opens = template.opens_think;
        self.templates.write().unwrap().insert(entry.id.clone(), template);
        let multi = eng.supports_multi_slot();
        self.active_max_ctx.store(eng.max_ctx() as u64, Ordering::Relaxed);
        self.cache_engine_status(&entry.id, &eng);
        {
            let mut native = self.native.lock().await;
            // A reload of the same model must not inherit the previous engine's idle deadline.
            self.batcher.cancel_idle_timer();
            *native = Some(ActiveNative {
                id: entry.id.clone(),
                engine: eng,
            });
        }
        *self.active_meta.write().unwrap() = Some((entry.id.clone(), fam, multi, opens));
        self.governor
            .lock()
            .await
            .set_state(&entry.id, vram, ModelResidencyState::ActiveGpu, Instant::now());
        Ok((fam, multi))
    }

    pub async fn ensure_bridge(&self, entry: &CatalogEntry) -> Result<String, String> {
        if entry.is_speech() {
            return Err(speech_cannot_chat(entry));
        }
        if entry.is_encoder() {
            return Err(format!(
                "`{}` cannot chat; it is for /v1/{}",
                entry.id,
                if entry.is_reranker { "rerank" } else { "embeddings" }
            ));
        }
        if is_tts_arch(&entry.arch) {
            return Err(format!(
                "`{}` turns text into speech and cannot chat; send text to /v1/audio/speech",
                entry.id
            ));
        }
        {
            let br = self.bridges.lock().await;
            if let Some(h) = br.get(&entry.id) {
                self.governor.lock().await.touch(&entry.id, Instant::now());
                return Ok(h.base_addr());
            }
        }
        let _load_guard = self.load_lock.lock().await;
        {
            let br = self.bridges.lock().await;
            if let Some(h) = br.get(&entry.id) {
                self.governor.lock().await.touch(&entry.id, Instant::now());
                return Ok(h.base_addr());
            }
        }
        let est = entry.size_bytes + 512 * 1024 * 1024;
        let evict = {
            let mut g = self.governor.lock().await;
            self.refresh_uma_budget(&mut g);
            match g.plan(est) {
                Admission::EvictFirst(v) => v,
                _ => Vec::new(),
            }
        };
        for old in evict {
            self.sleep_model_locked(&old).await;
        }
        let catalog = self.catalog();
        let mmproj = entry.path.parent().and_then(|dir| {
            catalog
                .iter()
                .find(|c| c.is_mmproj && c.arch == "clip" && c.path.parent() == Some(dir))
                .map(|c| c.path.as_path())
        });
        let port = self.next_bridge_port.fetch_add(1, Ordering::Relaxed) as u16;
        let handle = self
            .llama_bridge
            .spawn_model(&entry.id, &entry.path, mmproj, &self.presets, port)
            .await?;
        let addr = handle.base_addr();
        self.bridges.lock().await.insert(entry.id.clone(), handle);
        self.governor
            .lock()
            .await
            .set_state(&entry.id, est, ModelResidencyState::ActiveGpu, Instant::now());
        Ok(addr)
    }

    pub async fn status_snapshot(&self) -> StatusSnapshot {
        let models = {
            let catalog = self.catalog();
            let kinds: Vec<&'static str> = catalog.iter().map(|e| self.engine_kind(e)).collect();
            let mods: Vec<Vec<&'static str>> = catalog.iter().map(|e| self.modalities(e)).collect();
            let g = self.governor.lock().await;
            catalog
                .iter()
                .zip(kinds)
                .zip(mods)
                .map(|((e, kind), modalities)| ModelStatus {
                    id: e.id.clone(),
                    aliases: self.aliases_of(e),
                    arch: e.arch.clone(),
                    quant: e.quant_summary.clone(),
                    size_bytes: e.size_bytes,
                    sha256: e.sha256.clone(),
                    engine: kind.into(),
                    residency: g.state_of(&e.id),
                    is_mmproj: e.is_mmproj,
                    modalities,
                })
                .collect()
        };
        let (gpu, host_memory, cpu) = {
            let now = Instant::now();
            let cached = {
                let guard = self.telemetry_cache.lock().unwrap_or_else(|e| e.into_inner());
                guard
                    .as_ref()
                    .and_then(|(ts, g, hm, ci)| (now.duration_since(*ts) < Duration::from_millis(400)).then_some((*g, *hm, *ci)))
            };
            match cached {
                Some(hit) => hit,
                None => {
                    let g = self.live_gpu_telemetry();
                    let hm = host_memory();
                    let ci = cpu_info();
                    let mut guard = self.telemetry_cache.lock().unwrap_or_else(|e| e.into_inner());
                    *guard = Some((now, g, hm, ci));
                    (g, hm, ci)
                }
            }
        };
        // The batcher holds the engine lock for a whole generation: never wait for it here (the
        // status endpoint would hang until the reply finished). Serve the last idle snapshot of
        // the same model with `generating: true` instead; pager counters may then be stale.
        let active = match self.native.try_lock() {
            Ok(guard) => {
                let fresh = guard.as_ref().map(|a| engine_status(&a.id, &a.engine));
                *self.active_status_cache.lock().unwrap_or_else(|e| e.into_inner()) = fresh.clone();
                fresh
            }
            Err(_) => {
                let loaded = self.active_meta.read().unwrap().as_ref().map(|m| m.0.clone());
                let cached = self.active_status_cache.lock().unwrap_or_else(|e| e.into_inner()).clone();
                cached
                    .filter(|c| Some(&c.id) == loaded.as_ref())
                    .map(|c| ActiveEngineStatus { generating: true, ..c })
            }
        };
        let sleep_idle_seconds = self.governor.lock().await.cfg.sleep_idle_seconds;
        let (selected_gpu, gpu_devices) = self.gpu_devices_status();
        StatusSnapshot {
            gpu,
            gpu_devices,
            selected_gpu,
            host_memory,
            cpu,
            hip: self.hip.clone(),
            tokens_generated_total: self.tokens_generated_total.load(Ordering::Relaxed),
            kv_radix_hits_total: self.kv_radix_hits_total.load(Ordering::Relaxed),
            prompt_tokens_total: self.prompt_tokens_total.load(Ordering::Relaxed),
            requests_total: self.requests_total.load(Ordering::Relaxed),
            sleep_idle_seconds,
            models,
            active,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelStatus {
    pub id: String,
    /// Other names from the preset file (`alias`) that requests can use.
    pub aliases: Vec<String>,
    pub arch: String,
    pub quant: String,
    pub size_bytes: u64,
    pub sha256: Option<String>,
    pub engine: String,
    pub residency: ModelResidencyState,
    pub is_mmproj: bool,
    /// Inputs a chat model accepts (`text`, `image`, `audio`); `speech` for a text-to-speech model; empty for projector files.
    pub modalities: Vec<&'static str>,
}

/// Status of a loaded engine (taken while its lock is held).
pub(crate) fn engine_status(id: &str, e: &NativeEngine) -> ActiveEngineStatus {
    let st = e.pager_stats();
    ActiveEngineStatus {
        id: id.to_string(),
        backend: e.backend_name().to_string(),
        kv_format: e.kv_format().to_string(),
        max_ctx: e.max_ctx(),
        kv_capacity: e.kv_capacity(),
        kv_pages: e.kv_pages(),
        estimated_vram_bytes: e.estimated_vram_bytes(),
        pager_hits: st.hits,
        pager_misses: st.misses,
        pager_evictions: st.evictions,
        pager_allocs: st.allocs,
        expert_cache: e.expert_cache_totals().map(|t| ExpertCacheStatus {
            hits: t.hits,
            misses: t.misses,
            fill_bytes: t.fill_bytes,
        }),
        generating: false,
    }
}

impl AppState {
    /// Refreshes the status snapshot served while the engine is busy (call with the lock held).
    pub(crate) fn cache_engine_status(&self, id: &str, e: &NativeEngine) {
        *self.active_status_cache.lock().unwrap_or_else(|e| e.into_inner()) = Some(engine_status(id, e));
    }

    /// Updates the runtime idle-sleep timeout (`0` disables automatic idle sleep).
    pub(crate) async fn set_sleep_idle_seconds(&self, secs: u64) {
        let mut g = self.governor.lock().await;
        g.cfg.sleep_idle_seconds = secs;
        let now = Instant::now();
        let active_ids: Vec<String> = g.snapshot().into_iter().map(|m| m.id).collect();
        for id in active_ids {
            g.touch(&id, now);
        }
    }

    /// The memory a load would find: the resident native model is unloaded first, so what it holds (an estimate) counts
    /// as free, up to the selected card's memory less a desktop reserve. Reads the status snapshot: the engine itself
    /// is locked while it generates.
    pub(crate) fn free_mem_for_load(&self) -> ocak_engine::fit::FreeMem {
        let free = ocak_engine::fit::FreeMem::now(self.cfg.backend);
        let resident = self
            .active_status_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|a| a.estimated_vram_bytes);
        let Some(resident) = resident else { return free };
        let chosen = ocak_engine::resolve_gpu_index(&self.vk_devices, ocak_engine::preferred_gpu().as_deref()).ok();
        let total = self.vk_devices.iter().find(|d| Some(d.index) == chosen).map_or(0, |d| d.vram_bytes);
        free.released(resident, total.saturating_sub(768 << 20))
    }

    /// The memory this PC normally offers, for advice that outlives the moment: a game or a browser holding memory
    /// right now should not turn the recommendation into a tiny model. Also returns how much video memory other
    /// programs hold beyond the usual desktop, when it is enough to matter.
    pub(crate) fn usual_mem(&self) -> (ocak_engine::fit::FreeMem, Option<u64>) {
        let mut mem = self.free_mem_for_load();
        let host = ocak_sysfs::amdgpu::host_memory();
        mem.host = mem.host.map(|h| h.max(host.total_bytes / 10 * 7));
        let chosen = ocak_engine::resolve_gpu_index(&self.vk_devices, ocak_engine::preferred_gpu().as_deref()).ok();
        let card = self.vk_devices.iter().find(|d| Some(d.index) == chosen && d.discrete);
        let mut busy = None;
        if let (Some(card), Some(free)) = (card, mem.vram) {
            let usual = card.vram_bytes.saturating_sub(1 << 30);
            busy = Some(usual.saturating_sub(free)).filter(|b| *b > 1 << 30);
            mem.vram = Some(free.max(usual));
        }
        (mem, busy)
    }

    /// Live GPU telemetry matching the currently selected Vulkan device (AMD sysfs or NVIDIA NVML).
    fn live_gpu_telemetry(&self) -> Option<GpuTelemetry> {
        let selected = ocak_engine::resolve_gpu_index(&self.vk_devices, ocak_engine::preferred_gpu().as_deref())
            .ok()
            .and_then(|i| self.vk_devices.iter().find(|d| d.index == i));
        match selected {
            Some(d) if d.vendor_id == 0x10de => ocak_sysfs::discover_nvidia_gpu(Some(&d.name)).map(|g| g.telemetry()),
            Some(d) if d.vendor_id == 0x1002 => amd_gpu().map(|g| g.telemetry()),
            Some(_) => None,
            None => amd_gpu()
                .map(|g| g.telemetry())
                .or_else(|| ocak_sysfs::discover_nvidia_gpu(None).map(|g| g.telemetry())),
        }
    }

    /// Returns `(selected_gpu_override, gpu_devices)` for status/settings responses.
    pub(crate) fn gpu_devices_status(&self) -> (Option<String>, Vec<GpuDeviceStatus>) {
        let sel = ocak_engine::preferred_gpu();
        let chosen = ocak_engine::resolve_gpu_index(&self.vk_devices, sel.as_deref()).ok();
        let devs = self
            .vk_devices
            .iter()
            .map(|d| GpuDeviceStatus {
                index: d.index,
                name: d.name.clone(),
                vram_bytes: d.vram_bytes,
                discrete: d.discrete,
                selected: chosen == Some(d.index),
            })
            .collect();
        (sel, devs)
    }

    /// Updates the preferred GPU (`None` / `"auto"` = automatic). If a model is currently resident,
    /// unloads it so the next load initializes on the newly selected GPU. Returns `Ok(true)` if an
    /// active model was unloaded.
    pub(crate) async fn set_gpu(&self, selector: Option<String>) -> Result<bool, String> {
        let clean = selector
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"));
        if !self.vk_devices.is_empty() {
            ocak_engine::resolve_gpu_index(&self.vk_devices, clean.as_deref())?;
        }
        let prev = ocak_engine::preferred_gpu();
        if prev == clean && ocak_engine::gpu_list().is_none() {
            return Ok(false);
        }
        let _load_guard = self.load_lock.lock().await;
        let mut unloaded = false;
        let active_id = self.active_meta.read().unwrap().as_ref().map(|m| m.0.clone());
        if let Some(id) = active_id {
            self.sleep_model_locked(&id).await;
            unloaded = true;
        }
        if let Some(old) = self.vision.lock().await.take() {
            let _ = tokio::task::spawn_blocking(move || drop(old)).await;
            unloaded = true;
        }
        if let Some(old) = self.audio.lock().await.take() {
            let _ = tokio::task::spawn_blocking(move || drop(old)).await;
            unloaded = true;
        }
        if let Some((asr_id, old)) = self.asr.lock().await.take() {
            let _ = tokio::task::spawn_blocking(move || drop(old)).await;
            self.governor
                .lock()
                .await
                .set_state(&asr_id, 0, ModelResidencyState::WarmSleep, Instant::now());
            unloaded = true;
        }
        ocak_engine::set_preferred_gpu(clean);
        let vram_total = selected_vram_total(&self.vk_devices, amd_gpu().as_ref(), ocak_engine::preferred_gpu().as_deref());
        self.governor.lock().await.cfg.vram_total_bytes = vram_total;
        *self.telemetry_cache.lock().unwrap_or_else(|e| e.into_inner()) = None;
        Ok(unloaded)
    }
}

async fn trim_glibc_heap() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    let _ = tokio::task::spawn_blocking(|| unsafe {
        libc::malloc_trim(0);
    })
    .await;
}

#[derive(Debug, Clone, Serialize)]
pub struct ActiveEngineStatus {
    pub id: String,
    pub backend: String,
    pub kv_format: String,
    pub max_ctx: usize,
    /// Tokens the KV caches are allocated for now (they grow on demand up to `max_ctx`).
    pub kv_capacity: usize,
    pub kv_pages: usize,
    pub estimated_vram_bytes: u64,
    pub pager_hits: u64,
    pub pager_misses: u64,
    pub pager_evictions: u64,
    pub pager_allocs: u64,
    /// Routed-expert VRAM caches since load (MoE layers whose experts live in host memory); None without one.
    pub expert_cache: Option<ExpertCacheStatus>,
    /// The engine was busy generating; the other fields are the last idle snapshot.
    pub generating: bool,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct ExpertCacheStatus {
    /// Expert lookups served from the VRAM cache.
    pub hits: u64,
    /// Lookups that copied the expert in from host memory.
    pub misses: u64,
    /// Bytes those copies moved (over PCIe on a discrete GPU).
    pub fill_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct GpuDeviceStatus {
    pub index: usize,
    pub name: String,
    pub vram_bytes: u64,
    pub discrete: bool,
    pub selected: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct StatusSnapshot {
    pub gpu: Option<GpuTelemetry>,
    /// Eligible Vulkan 1.3+ compute devices detected at startup.
    pub gpu_devices: Vec<GpuDeviceStatus>,
    /// Active GPU selector override (`None` = auto).
    pub selected_gpu: Option<String>,
    pub host_memory: HostMemory,
    pub cpu: CpuInfo,
    pub hip: HipProbe,
    pub tokens_generated_total: u64,
    pub kv_radix_hits_total: u64,
    pub prompt_tokens_total: u64,
    pub requests_total: u64,
    /// Current automatic idle-sleep timeout in seconds (`0` = disabled).
    pub sleep_idle_seconds: u64,
    pub models: Vec<ModelStatus>,
    /// Effective settings of the currently resident native model (after VRAM/RAM clamping).
    pub active: Option<ActiveEngineStatus>,
}

fn amd_vram_total(g: &GpuDevice) -> u64 {
    let t = g.telemetry();
    if t.is_apu() && ocak_engine::amd_apu_selected() {
        let host = ocak_sysfs::amdgpu::host_memory().available_bytes;
        if host > 0 {
            return t.effective_total_bytes().min(host);
        }
    }
    t.effective_total_bytes()
}

fn vram_total_for_selected(selected: Option<&ocak_engine::GpuDeviceInfo>, amd_bytes: Option<u64>, nv_bytes: Option<u64>) -> u64 {
    const FALLBACK: u64 = 12 << 30;
    let positive = |b: Option<u64>| b.filter(|&v| v > 0);
    match selected {
        Some(d) if d.vendor_id == 0x10de => positive(nv_bytes).or_else(|| positive(Some(d.vram_bytes))).unwrap_or(FALLBACK),
        Some(d) if d.vendor_id == 0x1002 => positive(amd_bytes).or_else(|| positive(Some(d.vram_bytes))).unwrap_or(FALLBACK),
        Some(d) => positive(Some(d.vram_bytes)).unwrap_or(FALLBACK),
        None => positive(amd_bytes).or_else(|| positive(nv_bytes)).unwrap_or(FALLBACK),
    }
}

/// The AMD card in use. Looked up each time: another GPU can be selected while the server runs.
fn amd_gpu() -> Option<GpuDevice> {
    ocak_engine::amd_gpu_in_use(ocak_engine::BackendKind::Vulkan)
}

fn selected_vram_total(vk_devices: &[ocak_engine::GpuDeviceInfo], amd_gpu: Option<&GpuDevice>, selector: Option<&str>) -> u64 {
    let selected = ocak_engine::resolve_gpu_index(vk_devices, selector)
        .ok()
        .and_then(|i| vk_devices.iter().find(|d| d.index == i));
    let amd_bytes = match selected {
        Some(d) if d.vendor_id == 0x1002 => amd_gpu.map(amd_vram_total),
        None => amd_gpu.map(amd_vram_total),
        Some(_) => None,
    };
    let nv_bytes = match selected {
        Some(d) if d.vendor_id == 0x10de => ocak_sysfs::discover_nvidia_gpu(Some(&d.name)).map(|g| g.telemetry().vram_total_bytes),
        None => ocak_sysfs::discover_nvidia_gpu(None).map(|g| g.telemetry().vram_total_bytes),
        Some(_) => None,
    };
    vram_total_for_selected(selected, amd_bytes, nv_bytes)
}

fn default_kv_pages(max_ctx: usize, low_ram_uma: bool, low_vram_discrete: bool) -> usize {
    if low_ram_uma || low_vram_discrete {
        (max_ctx.div_ceil(16) + 16).max(256)
    } else {
        (max_ctx / 16 * 2).max(1024)
    }
}

#[cfg(test)]
mod tests {
    use super::{default_kv_pages, vram_total_for_selected, AppState};
    use crate::ServerConfig;
    use ocak_engine::GpuDeviceInfo;
    use ocak_sysfs::{cpu_info, HostMemory};
    use std::time::Instant;

    #[test]
    fn default_kv_pages_scales_for_low_vram_and_uma() {
        // Standard >4 GiB discrete GPU keeps 2x context (at least 1024 pages).
        assert_eq!(default_kv_pages(4096, false, false), 1024);
        assert_eq!(default_kv_pages(16384, false, false), 2048);
        // <=4 GiB discrete GPU defaults to 1x context + 16 pages (at least 256).
        assert_eq!(default_kv_pages(4096, false, true), 272);
        assert_eq!(default_kv_pages(2048, false, true), 256);
        // <=16 GiB APU keeps the same 1x context + 16 pages default.
        assert_eq!(default_kv_pages(4096, true, false), 272);
    }

    #[test]
    fn vram_total_matches_selected_device_vendor() {
        const GIB: u64 = 1 << 30;
        let dev = |vendor_id, vram_bytes| GpuDeviceInfo {
            index: 0,
            name: "test".into(),
            vendor_id,
            subgroup_size: 32,
            vram_bytes,
            discrete: true,
            pci: None,
        };
        let nv = dev(0x10de, 8 * GIB);
        let amd = dev(0x1002, 12 * GIB);
        let intel = dev(0x8086, 16 * GIB);
        let empty_intel = dev(0x8086, 0);
        // NVIDIA prefers NVML reading, else Vulkan heap, else 12 GiB fallback.
        assert_eq!(vram_total_for_selected(Some(&nv), Some(24 * GIB), Some(6 * GIB)), 6 * GIB);
        assert_eq!(vram_total_for_selected(Some(&nv), Some(24 * GIB), None), 8 * GIB);
        // AMD prefers sysfs reading, else Vulkan heap.
        assert_eq!(vram_total_for_selected(Some(&amd), Some(10 * GIB), Some(6 * GIB)), 10 * GIB);
        assert_eq!(vram_total_for_selected(Some(&amd), None, Some(6 * GIB)), 12 * GIB);
        // Intel / other vendors use their Vulkan heap, never an unrelated AMD/NVIDIA reading.
        assert_eq!(vram_total_for_selected(Some(&intel), Some(10 * GIB), Some(6 * GIB)), 16 * GIB);
        assert_eq!(vram_total_for_selected(Some(&empty_intel), Some(10 * GIB), Some(6 * GIB)), 12 * GIB);
        // No Vulkan selection falls back AMD -> NVIDIA -> 12 GiB.
        assert_eq!(vram_total_for_selected(None, Some(10 * GIB), Some(6 * GIB)), 10 * GIB);
        assert_eq!(vram_total_for_selected(None, None, Some(6 * GIB)), 6 * GIB);
        assert_eq!(vram_total_for_selected(None, None, None), 12 * GIB);
    }

    #[tokio::test]
    async fn set_gpu_refreshes_vram_budget_and_clears_telemetry_cache() {
        struct Restore(Option<String>);
        impl Drop for Restore {
            fn drop(&mut self) {
                ocak_engine::set_preferred_gpu(self.0.take());
            }
        }
        let _restore = Restore(ocak_engine::preferred_gpu());
        const GIB: u64 = 1 << 30;
        let dir = std::env::temp_dir().join(format!("ocak-set-gpu-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut state = AppState::new(ServerConfig {
            models_dirs: vec![dir.clone()],
            ..Default::default()
        });
        std::sync::Arc::get_mut(&mut state).unwrap().vk_devices = vec![
            GpuDeviceInfo {
                index: 0,
                name: "Intel Arc A".into(),
                vendor_id: 0x8086,
                subgroup_size: 16,
                vram_bytes: 8 * GIB,
                discrete: true,
                pci: None,
            },
            GpuDeviceInfo {
                index: 1,
                name: "Intel Arc B".into(),
                vendor_id: 0x8086,
                subgroup_size: 16,
                vram_bytes: 16 * GIB,
                discrete: true,
                pci: None,
            },
        ];
        ocak_engine::set_preferred_gpu(Some("0".into()));
        *state.telemetry_cache.lock().unwrap() = Some((Instant::now(), None, HostMemory::default(), cpu_info()));
        state.set_gpu(Some("1".into())).await.unwrap();
        assert_eq!(state.governor.lock().await.cfg.vram_total_bytes, 16 * GIB);
        assert!(state.telemetry_cache.lock().unwrap().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
