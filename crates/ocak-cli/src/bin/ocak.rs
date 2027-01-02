use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use ocak_engine::{BackendKind, EngineOptions, GenRequest, NativeEngine, SamplerParams};
use ocak_federation::{cosine_similarity, eval_with_llama_oracle, hip_probe, StrataBridge};
use ocak_gguf::catalog::scan;
use ocak_gguf::preset::Presets;
use ocak_sysfs::{cpu_info, discover_amd_gpu, host_memory};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(name = "ocak", version, about = "Ocak ground-up LLM CLI & TUI")]
struct Cli {
    /// Select GPU by 0-based index (from `ocak hw`) or case-insensitive name substring (e.g. `1` or `RTX 5060`)
    #[arg(long, global = true, env = "OCAK_GPU")]
    gpu: Option<String>,
    /// Split one model over these GPUs, by index or name, in this order: `0,1`, or `all` (experimental)
    #[arg(long, global = true, env = "OCAK_GPUS")]
    gpus: Option<String>,
    /// Share of the layers for each GPU in --gpus, such as `3,1` [default: by free memory and speed]
    #[arg(long, global = true, env = "OCAK_GPU_SPLIT")]
    gpu_split: Option<String>,
    /// Run the DFlash drafter on this GPU (index or name) instead of the model's
    #[arg(long, global = true, env = "OCAK_DRAFT_GPU")]
    draft_gpu: Option<String>,
    #[command(subcommand)]
    cmd: Cmd,
}

fn default_models_dir() -> PathBuf {
    if let Ok(d) = std::env::var("OCAK_MODELS_DIR") {
        if !d.is_empty() {
            return PathBuf::from(d);
        }
    }
    std::env::var("HOME")
        .map(|h| PathBuf::from(h).join("models"))
        .unwrap_or_else(|_| PathBuf::from("./models"))
}

#[path = "../assess.rs"]
mod assess;
#[path = "../chat.rs"]
mod chat;
#[path = "../connect.rs"]
mod connect;
#[path = "../hf.rs"]
mod hf;
#[path = "../run.rs"]
mod run;
#[path = "../shrink.rs"]
mod shrink;
#[path = "../top.rs"]
mod top;
#[path = "../update.rs"]
mod update;

#[derive(Subcommand)]
enum Cmd {
    /// Replace this `ocak` and `ocakd` with the latest release from GitHub
    Update {
        /// Install this release instead, e.g. v0.20.0 (an older one too)
        version: Option<String>,
        /// Only tell whether there is a newer release
        #[arg(long, conflicts_with = "version")]
        check: bool,
    },
    /// Print live GPU/CPU/Vulkan/HIP hardware telemetry
    Hw {
        /// Also time host<->GPU and on-GPU copies on the selected Vulkan device (about 2 s, 768 MiB of memory)
        #[arg(long)]
        measure: bool,
    },
    /// Inspect local GGUF models, .digest SHA-256 cache, and models-preset.ini
    Inspect {
        #[arg(long, env = "OCAK_MODELS_DIR")]
        models_dir: Option<PathBuf>,
        #[arg(long)]
        extra_dir: Option<PathBuf>,
    },
    /// Answer one prompt from the command line, without a server (the answer goes to stdout, everything else to stderr)
    Run {
        #[arg(long)]
        model: PathBuf,
        /// The message to the model
        #[arg(long)]
        prompt: Option<String>,
        /// Read the message from a file, `-` for stdin; a --prompt is added after it. Without either, piped input is read
        #[arg(long)]
        prompt_file: Option<PathBuf>,
        /// Send the text as is, without the model's chat format (base models, benchmarks)
        #[arg(long)]
        raw: bool,
        /// Ask the model to answer without thinking first
        #[arg(long, conflicts_with = "raw")]
        no_think: bool,
        /// Most tokens to generate [default: until the model is done or the context is full; 64 with --raw]
        #[arg(long)]
        max_tokens: Option<usize>,
        #[arg(long, default_value = "vk")]
        backend: String,
        #[arg(long, default_value_t = 0.0)]
        temp: f32,
        /// Top-k sampling limit (0 disables top-k)
        #[arg(long, default_value_t = 40)]
        top_k: usize,
        /// Nucleus (top-p) sampling threshold
        #[arg(long, default_value_t = 0.95)]
        top_p: f32,
        /// Min-p sampling threshold (0 disables min-p)
        #[arg(long, default_value_t = 0.0)]
        min_p: f32,
        /// Repetition penalty (1.0 disables)
        #[arg(long, default_value_t = 1.0)]
        repeat_penalty: f32,
        /// Random seed (0 = random per run)
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Context window in tokens (KV cache is sized to fit it) [default: 8192, 2048 with --raw, more for a long prompt]
        #[arg(long)]
        max_ctx: Option<usize>,
    },
    /// Dump the logits after prefilling prefixes (25/50/75/100%) of a text file, for comparing KV cache variants
    KvProbe {
        /// vk (default), hip or cpu
        #[arg(long, default_value = "vk")]
        backend: String,
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        prompt_file: PathBuf,
        /// Output file: f32 logits, 4 prefixes in a row
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 4096)]
        max_ctx: usize,
    },
    /// Top predictions for consecutive tokens at several depths of a long text (JSON), for checking long-context quality
    /// against another engine or KV cache layout: see scripts/depth_compare.py
    DepthProbe {
        /// vk (default), hip or cpu
        #[arg(long, default_value = "vk")]
        backend: String,
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        prompt_file: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// Context lengths (tokens) to look at
        #[arg(long, value_delimiter = ',', default_value = "1000,4000,16000")]
        depths: Vec<usize>,
        /// Consecutive tokens at each depth
        #[arg(long, default_value_t = 64)]
        steps: usize,
    },
    /// Compare native Vulkan & CPU AVX2 logits against libllama.so C oracle
    ParityTest {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value = "The capital of France is")]
        prompt: String,
        #[arg(long, default_value_t = 16)]
        steps: usize,
        /// Minimum logit cosine similarity between Ocak's Vulkan and CPU paths (raise/lower for prompts far from the
        /// training distribution).
        #[arg(long, default_value_t = 0.999)]
        min_cos: f64,
        /// Minimum logit cosine similarity of either Ocak path against libllama. Looser: llama.cpp quantizes
        /// activations its own way (healthy builds score 0.995-0.9997, Qwen3-4B lowest).
        #[arg(long, default_value_t = 0.99)]
        min_cos_ref: f64,
    },
    /// Print the token ids of a text with a GGUF model's tokenizer (BOS added, special tokens parsed)
    Tokenize {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        text: String,
    },
    /// Verify native Qwen3.5/RVN NextN MTP draft head predictions against main trunk
    MtpTest {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value = "The capital of France is")]
        prompt: String,
    },
    /// Speak a text with Kokoro: writes a WAV or MP3 file
    Tts {
        /// The text
        #[arg(value_name = "TEXT", required_unless_present_any = ["file", "voices"])]
        text: Option<String>,
        /// Read the text from this file
        #[arg(long)]
        file: Option<PathBuf>,
        /// The Kokoro model (default: the first one in the models folder)
        #[arg(long)]
        model: Option<PathBuf>,
        /// The file with the voices (default: the mmproj file next to the model)
        #[arg(long)]
        mmproj: Option<PathBuf>,
        /// Voice, e.g. `af_heart` (American) or `bm_george` (British); see --voices
        #[arg(long)]
        voice: Option<String>,
        /// Speed of the speech, 0.25 to 4
        #[arg(long, default_value_t = 1.0)]
        speed: f32,
        /// The file to write: MP3 when the name ends in .mp3, else WAV
        #[arg(long, short, default_value = "speech.wav")]
        out: PathBuf,
        /// The text already is phonemes, in Kokoro's symbols
        #[arg(long)]
        phonemes: bool,
        /// List the voices and stop
        #[arg(long)]
        voices: bool,
    },
    /// Write down the speech in an audio file (WAV, MP3, FLAC, Ogg, M4A, WebM) with Whisper, Parakeet, Cohere Transcribe or Qwen3-ASR
    Asr {
        /// The audio file
        #[arg(value_name = "FILE", required_unless_present = "wav")]
        file: Option<PathBuf>,
        #[arg(long)]
        model: Option<PathBuf>,
        /// Audio projector of Qwen3-ASR (default: the mmproj file next to the model)
        #[arg(long)]
        mmproj: Option<PathBuf>,
        #[arg(long, hide = true)]
        wav: Option<PathBuf>,
        /// Spoken language as a two-letter code, e.g. `tr` (default: detect it; Whisper only)
        #[arg(long)]
        language: Option<String>,
        /// Print the time in front of every segment (Whisper only)
        #[arg(long)]
        timestamps: bool,
        #[arg(long, default_value = "vk")]
        backend: String,
    },
    /// Long-context counting parity test ("Counting: 1, 2, ..., N," -> expects N+1) across native architectures
    CountTest {
        #[arg(long, env = "OCAK_MODELS_DIR")]
        models_dir: Option<PathBuf>,
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long, default_value = "vk")]
        backend: String,
    },
    /// Benchmark prefill and decode throughput across local native GGUF models and emit a Markdown table
    Bench {
        #[arg(long, env = "OCAK_MODELS_DIR")]
        models_dir: Option<PathBuf>,
        #[arg(long)]
        filter: Option<String>,
        #[arg(long, default_value_t = 128)]
        prompt_tokens: usize,
        #[arg(long, default_value_t = 64)]
        decode_tokens: usize,
        #[arg(long, default_value = "vk")]
        backend: String,
    },
    /// Download a GGUF from Hugging Face: `owner/repo`, `owner/repo:Q4_K_M`, `owner/repo/file.gguf` or a URL
    Pull {
        spec: String,
        #[arg(long, env = "OCAK_MODELS_DIR")]
        models_dir: Option<PathBuf>,
        /// Hugging Face token for gated or private repos.
        #[arg(long, env = "HF_TOKEN", hide_env_values = true)]
        token: Option<String>,
        /// Also download the repository's DFlash drafter for this model (faster answers on Vulkan).
        #[arg(long)]
        drafter: bool,
    },
    /// Chat in the terminal with a model served by ocakd (starts a private ocakd when none is running)
    Chat {
        /// Model id (or part of it); asked for when several are available.
        model: Option<String>,
        #[arg(long, default_value = "127.0.0.1:8090")]
        addr: String,
        #[arg(long)]
        system: Option<String>,
        #[arg(long, env = "OCAK_API_KEY", hide_env_values = true)]
        api_key: Option<String>,
        #[arg(long, env = "OCAK_MODELS_DIR")]
        models_dir: Option<PathBuf>,
        /// Context window when this command starts its own ocakd [default: `ctx-size` from the preset file, else 16384]
        #[arg(long)]
        max_ctx: Option<usize>,
        #[arg(long)]
        max_tokens: Option<u32>,
        #[arg(long)]
        temp: Option<f32>,
    },
    /// Live dashboard of a running ocakd (GPU, memory, throughput, loaded model, models)
    Top {
        #[arg(long, default_value = "127.0.0.1:8090")]
        addr: String,
        /// API key of an ocakd started with --api-key.
        #[arg(long, env = "OCAK_API_KEY")]
        api_key: Option<String>,
    },
    /// Will a model fit? Weights, KV cache and context from the GGUF header and the free VRAM/RAM, without loading it
    Assess {
        /// Model file, the id (or a unique part of it) of a model in the models folder, or a Hugging Face model as
        /// for `ocak pull` (owner/repo[:QUANT]): only its header is read, not the weights
        model: String,
        /// Context to plan for, in tokens
        #[arg(long, default_value_t = 32768)]
        ctx: usize,
        /// vk (default), hip or cpu
        #[arg(long, default_value = "vk")]
        backend: String,
        /// Plan for this much free VRAM (GiB) instead of what the GPU reports now
        #[arg(long)]
        vram: Option<f64>,
        #[arg(long, env = "OCAK_MODELS_DIR")]
        models_dir: Option<PathBuf>,
        /// Print the report as JSON
        #[arg(long)]
        json: bool,
        /// Hugging Face token for gated or private repositories
        #[arg(long, env = "HF_TOKEN", hide_env_values = true)]
        token: Option<String>,
    },
    /// Make a 3-bit (Q3_K) copy of a dense model that is a little too large for the GPU: smaller and, once it fits,
    /// much faster, for some loss of quality. The original stays as it is
    Shrink {
        /// Model file, or the id (or a unique part of it) of a model in the models folder
        model: String,
        /// File to write [default: next to the model, named ...-Q3_K_S.gguf]
        #[arg(long)]
        out: Option<PathBuf>,
        /// Also for models that gain little from it (mixture of experts)
        #[arg(long)]
        force: bool,
        /// Preserve the first and last N layers at their original quantization for higher quality
        #[arg(long, default_value_t = 0)]
        keep_edges: usize,
        /// Shrink only 3D MoE routed-expert tensors, leaving attention and shared weights untouched
        #[arg(long)]
        experts_only: bool,
        #[arg(long, env = "OCAK_MODELS_DIR")]
        models_dir: Option<PathBuf>,
    },
    /// Split routed MoE experts into a 4K-aligned .ocak-exp sidecar + tiny backbone.gguf (+0 GiB total disk, reversible)
    SplitExperts {
        /// Path to source GGUF (or backbone.gguf when --restore is set)
        #[arg(long)]
        model: PathBuf,
        /// Output path [default: ...-backbone.gguf for split; required for --restore]
        #[arg(long)]
        out: Option<PathBuf>,
        /// Companion .ocak-exp sidecar path [default: <model>.ocak-exp; reused if already valid]
        #[arg(long)]
        sidecar: Option<PathBuf>,
        /// Delete the original GGUF file(s) ONLY after verifying both backbone.gguf and .ocak-exp
        #[arg(long)]
        delete_source: bool,
        /// Reconstruct a standalone GGUF from backbone.gguf + .ocak-exp (100% lossless)
        #[arg(long)]
        restore: bool,
    },
    /// Point a coding agent at ocakd: writes Claude Code, OpenCode or Pi settings (backs up the file first)
    Connect {
        /// The agent to configure
        #[arg(value_enum)]
        tool: connect::Tool,
        /// Model id (or a unique part of it). Default: the model ocakd has loaded, else the only one available
        #[arg(long)]
        model: Option<String>,
        /// Address of ocakd
        #[arg(long, default_value = "127.0.0.1:8090")]
        addr: String,
        /// API key of an ocakd started with --api-key
        #[arg(long, env = "OCAK_API_KEY", hide_env_values = true)]
        api_key: Option<String>,
        /// Context window to list for models that are not loaded yet (default 32768)
        #[arg(long)]
        context: Option<u64>,
        /// Claude Code: write ~/.claude/settings.json (every project) instead of ./.claude/settings.local.json
        #[arg(long)]
        global: bool,
        /// Print the resulting config instead of writing it
        #[arg(long)]
        dry_run: bool,
        /// Remove the Ocak entries again
        #[arg(long)]
        remove: bool,
        /// Models folder to list when ocakd is not running
        #[arg(long, env = "OCAK_MODELS_DIR")]
        models_dir: Option<PathBuf>,
    },
}

fn top_k_str(logits: &[f32], tok: &ocak_tok::Tokenizer, k: usize) -> String {
    let mut idx: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    idx.sort_by(|a, b| b.1.total_cmp(&a.1));
    idx.truncate(k);
    idx.into_iter()
        .map(|(i, v)| format!("{i}({:?}:{v:.2})", tok.token_text(i as u32).unwrap_or("?")))
        .collect::<Vec<_>>()
        .join(", ")
}

fn main() -> Result<()> {
    // Windows has no $HOME; the rest of the workspace derives config/cache paths from it. Set it before
    // the runtime spawns worker threads: mutating the environment afterwards races with their reads.
    #[cfg(windows)]
    if std::env::var_os("HOME").is_none() {
        if let Some(p) = std::env::var_os("USERPROFILE") {
            std::env::set_var("HOME", p);
        }
    }
    let cli = Cli::parse();
    ocak_engine::set_gpu_options(
        cli.gpu.as_deref(),
        cli.gpus.as_deref(),
        cli.gpu_split.as_deref(),
        cli.draft_gpu.as_deref(),
    )
    .map_err(anyhow::Error::msg)?;
    ocak_engine::configure_apu_defaults();
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?
        .block_on(async_main(cli))
}

/// `ocak hw --measure`: copy rates on the selected Vulkan device. Host-memory reads bound every model whose weights
/// do not fit in VRAM (spilled layers, the expert cache's fills, GTT-resident experts), so a slow figure here
/// (PCIe link trained below its width or generation, a card in a chipset slot) explains slow offloaded decode.
fn measure_bandwidth() -> Result<()> {
    use ocak_vk::{Buffer, VkContext, VkError};
    const MIB: u64 = 1 << 20;
    let bytes = 256 * MIB;
    let ctx = VkContext::new_light()?;
    let host = ctx.create_gtt_buffer(bytes)?;
    let a = ctx.create_device_buffer(bytes)?;
    let b = ctx.create_device_buffer(bytes)?;
    // Best of five after a warm-up run: the figure is the link's rate, not the scheduler's noise.
    let best = |f: &dyn Fn() -> Result<(), VkError>| -> Result<f64> {
        f()?;
        let mut t_best = f64::MAX;
        for _ in 0..5 {
            let t = Instant::now();
            f()?;
            t_best = t_best.min(t.elapsed().as_secs_f64());
        }
        Ok(bytes as f64 / t_best / 1e9)
    };
    let copy = |src: &Buffer, dst: &Buffer| -> Result<(), VkError> {
        let mut r = ctx.begin();
        r.copy_buf_region(src, 0, dst, 0, bytes);
        r.finish_and_wait()
    };
    println!("Bandwidth on {} (256 MiB copies, best of 5):", ctx.device_name());
    println!("  host -> VRAM, main queue      : {:6.1} GB/s", best(&|| copy(&host, &a))?);
    println!("  VRAM -> host, main queue      : {:6.1} GB/s", best(&|| copy(&a, &host))?);
    println!("  VRAM -> VRAM                  : {:6.1} GB/s", best(&|| copy(&a, &b))?);
    if ctx.has_copy_queue() {
        let on_copyq = |groups: Option<u32>| -> Result<(), VkError> {
            let c = [(&host, &a, bytes)];
            let v = match groups {
                Some(g) => ctx.copy_async_groups(&c, 0, g)?,
                None => ctx.copy_async(&c, 0)?,
            };
            ctx.wait_copy(v)
        };
        println!("  host -> VRAM, copy queue      : {:6.1} GB/s", best(&|| on_copyq(Some(0)))?);
        println!("  host reads by a shader (wide) : {:6.1} GB/s", best(&|| on_copyq(Some(64)))?);
        println!("  prefill-overlap copy (narrow) : {:6.1} GB/s", best(&|| on_copyq(None))?);
    } else {
        println!("  (no separate copy queue: prefill copies do not overlap compute on this device)");
    }
    Ok(())
}

async fn async_main(cli: Cli) -> Result<()> {
    match cli.cmd {
        Cmd::Hw { measure } => {
            let cpu = cpu_info();
            let mem = host_memory();
            println!(
                "CPU: {} logical CPUs | AVX2={} FMA={} F16C={}",
                cpu.logical_cpus, cpu.avx2, cpu.fma, cpu.f16c
            );
            println!(
                "RAM: {:.2} GiB available / {:.2} GiB total",
                mem.available_bytes as f64 / (1u64 << 30) as f64,
                mem.total_bytes as f64 / (1u64 << 30) as f64
            );
            if let Some(g) = ocak_engine::amd_gpu_in_use(BackendKind::Vulkan).or_else(discover_amd_gpu) {
                let t = g.telemetry();
                let pci = g.pci_address().map(|p| format!(", PCI {p}")).unwrap_or_default();
                println!("AMD GPU ({} {:04x}:{:04x}{pci}):", g.card, g.vendor_id, g.device_id);
                println!(
                    "  VRAM: {:.2} / {:.2} GiB",
                    t.vram_used_bytes as f64 / (1u64 << 30) as f64,
                    t.vram_total_bytes as f64 / (1u64 << 30) as f64
                );
                println!(
                    "  GTT : {:.2} / {:.2} GiB",
                    t.gtt_used_bytes as f64 / (1u64 << 30) as f64,
                    t.gtt_total_bytes as f64 / (1u64 << 30) as f64
                );
                if t.is_apu() {
                    println!(
                        "  APU : {:.2} / {:.2} GiB unified ({:.2} GiB free)",
                        t.effective_used_bytes() as f64 / (1u64 << 30) as f64,
                        t.effective_total_bytes() as f64 / (1u64 << 30) as f64,
                        t.effective_free_bytes() as f64 / (1u64 << 30) as f64
                    );
                }
                println!(
                    "  Power: {:.1} W | Temp: {:.1} °C | Busy: {}%",
                    t.power_watts, t.temp_celsius, t.gpu_busy_percent
                );
            }
            let vk_devices = ocak_vk::VkContext::list_devices();
            let vk_sel = vk_devices.as_ref().ok().map(|devs| ocak_vk::VkContext::selected_device_index(devs));
            let nvidia_pref = vk_devices
                .as_ref()
                .ok()
                .zip(vk_sel.as_ref().and_then(|s| s.as_ref().ok()))
                .and_then(|(devs, &idx)| devs.iter().find(|d| d.index == idx && d.vendor_id == 0x10de))
                .map(|d| d.name.clone());
            if let Some(ng) = ocak_sysfs::discover_nvidia_gpu(nvidia_pref.as_deref()) {
                let t = ng.telemetry();
                println!("NVIDIA GPU ({}):", ng.name);
                println!(
                    "  VRAM: {:.2} / {:.2} GiB",
                    t.vram_used_bytes as f64 / (1u64 << 30) as f64,
                    t.vram_total_bytes as f64 / (1u64 << 30) as f64
                );
                println!(
                    "  Power: {:.1} W | Temp: {:.1} °C | Busy: {}%",
                    t.power_watts, t.temp_celsius, t.gpu_busy_percent
                );
            }
            match vk_devices {
                Ok(devs) if !devs.is_empty() => {
                    let sel = vk_sel.unwrap_or_else(|| ocak_vk::VkContext::selected_device_index(&devs));
                    println!("Vulkan 1.3+ devices (select with --gpu <index|name> or OCAK_GPU):");
                    for d in &devs {
                        let kind = if d.discrete { "discrete" } else { "integrated" };
                        let mark = if sel.as_ref().ok() == Some(&d.index) { " *" } else { "" };
                        let free = d
                            .vram_free
                            .map(|f| format!(", {:.2} GiB free", f as f64 / (1u64 << 30) as f64))
                            .unwrap_or_default();
                        println!(
                            "  [{}] {} ({kind}, subgroup={}, vram={:.2} GiB{free}){mark}",
                            d.index,
                            d.name,
                            d.subgroup_size,
                            d.vram_bytes as f64 / (1u64 << 30) as f64
                        );
                    }
                    if let Err(e) = sel {
                        println!("  Selection error: {e}");
                    }
                }
                Ok(_) => println!("Vulkan: no eligible 1.3+ compute devices found"),
                Err(e) => println!("Vulkan: unavailable ({e})"),
            }
            let hip = hip_probe();
            println!("HIP runtime: available={} ({})", hip.available, hip.detail);
            let strata = StrataBridge::probe();
            println!("Strata: binary_present={} ({})", strata.binary_present, strata.root.display());
            if measure {
                if let Err(e) = measure_bandwidth() {
                    println!("Bandwidth: could not measure ({e})");
                }
            }
        }
        Cmd::Inspect { models_dir, extra_dir } => {
            let models_dir = models_dir.unwrap_or_else(default_models_dir);
            let presets = Presets::load(&models_dir.join("models-preset.ini"));
            let mut dirs = vec![models_dir];
            if let Some(ed) = extra_dir {
                dirs.push(ed);
            }
            let entries = scan(&dirs);
            println!(
                "{:<34} {:<10} {:>8} {:<14} {:<10} QUANTS",
                "MODEL", "ARCH", "SIZE", "BACKEND", "SHA256"
            );
            for e in entries {
                let eng = inspect_backend(&e.arch);
                let sha = e.sha256.as_deref().map(|s| &s[..8]).unwrap_or("none");
                let has_p = if presets.models.contains_key(&e.id) { "*" } else { " " };
                println!(
                    "{}{:<33} {:<10} {:>6.2}GB {:<14} {:<10} {}",
                    has_p,
                    e.id,
                    e.arch,
                    e.size_bytes as f64 / (1u64 << 30) as f64,
                    eng,
                    sha,
                    e.quant_summary
                );
            }
        }
        Cmd::Run {
            model,
            prompt,
            prompt_file,
            raw,
            no_think,
            max_tokens,
            backend,
            temp,
            top_k,
            top_p,
            min_p,
            repeat_penalty,
            seed,
            max_ctx,
        } => {
            let bk = match backend.as_str() {
                "cpu" => BackendKind::CpuAvx2,
                "hip" => BackendKind::Hip,
                "vk" | "vulkan" => BackendKind::Vulkan,
                other => anyhow::bail!("unknown backend {other:?} (expected vk, hip or cpu)"),
            };
            let text = run::prompt_text(prompt, prompt_file.as_deref())?;
            let (base_ctx, reply) = if raw {
                (2048, max_tokens.unwrap_or(64))
            } else {
                (8192, max_tokens.unwrap_or(4096).min(1 << 20))
            };
            let max_ctx = max_ctx.unwrap_or_else(|| run::default_ctx(base_ctx, text.len(), reply));
            let t0 = Instant::now();
            let mut eng = NativeEngine::load(
                &model,
                EngineOptions {
                    backend: bk,
                    max_ctx,
                    kv_pages: 128,
                },
            )?;
            eprintln!(
                "Loaded {} on {} in {:.0} ms",
                model.display(),
                eng.backend_name(),
                t0.elapsed().as_secs_f64() * 1000.0
            );
            let chat = if raw {
                None
            } else {
                let c = ocak_server::oneshot::chat_prompt(&eng.tokenizer, &eng.cfg.arch, &text, !no_think);
                if c.is_none() {
                    eprintln!("ocak: the model has no chat template: the prompt is sent as is");
                }
                c
            };
            let max_tokens = max_tokens.unwrap_or(if chat.is_some() { usize::MAX } else { 64 });
            let (prompt, splitter) = chat.map_or((text, None), |c| (c.prompt, Some(c.splitter)));
            let mut printer = run::Printer::new(splitter);
            let req = GenRequest {
                prompt: prompt.into(),
                parse_special: true,
                max_tokens,
                sampler: SamplerParams {
                    temperature: temp,
                    top_k,
                    top_p,
                    min_p,
                    repeat_penalty,
                    seed,
                    ..Default::default()
                },
                stop: Vec::new(),
                json_mode: false,
                json_schema: None,
                forced_call: None,
                logprobs: None,
                thinking: None,
                images: Vec::new(),
                hiddens: None,
                call_tokens: None,
            };
            let res = eng.generate(&req, |_, piece| printer.push(piece))?;
            printer.finish();
            if !printer.answered && res.finish_reason == ocak_engine::FinishReason::Length {
                eprintln!("ocak: no answer yet when the limit was reached: raise --max-tokens / --max-ctx, or try --no-think");
            }
            if res.timings.mtp_drafted > 0 {
                let rate = 100.0 * res.timings.mtp_accepted as f64 / res.timings.mtp_drafted as f64;
                eprintln!(
                    "prompt: {} tok (cache={}) {:.1} tok/s | decode: {} tok {:.1} tok/s | mtp: {}/{} ({:.0}%)",
                    res.timings.prompt_n,
                    res.timings.cache_n,
                    res.timings.prompt_per_second,
                    res.timings.predicted_n,
                    res.timings.predicted_per_second,
                    res.timings.mtp_accepted,
                    res.timings.mtp_drafted,
                    rate
                );
            } else {
                eprintln!(
                    "prompt: {} tok (cache={}) {:.1} tok/s | decode: {} tok {:.1} tok/s",
                    res.timings.prompt_n,
                    res.timings.cache_n,
                    res.timings.prompt_per_second,
                    res.timings.predicted_n,
                    res.timings.predicted_per_second
                );
            }
            if let Some(report) = ocak_vk::take_gpu_profile_report() {
                eprintln!("{report}");
            }
            if let Some(ct) = eng.expert_cache_totals() {
                let total = ct.hits + ct.misses;
                let hit_pct = if total > 0 { 100.0 * ct.hits as f64 / total as f64 } else { 0.0 };
                let fill_mb = ct.fill_bytes as f64 / (1024.0 * 1024.0);
                let mb_per_tok = if res.timings.predicted_n > 0 {
                    fill_mb / res.timings.predicted_n as f64
                } else {
                    0.0
                };
                let implied_gb_s = mb_per_tok * res.timings.predicted_per_second / 1024.0;
                eprintln!(
                    "expert_cache: hits={} misses={} ({:.1}% hit) | fill={:.1} MiB ({:.2} MiB/tok, implied {:.2} GiB/s PCIe)",
                    ct.hits, ct.misses, hit_pct, fill_mb, mb_per_tok, implied_gb_s
                );
            }
        }
        Cmd::Update { version, check } => update::run(version.as_deref(), check)?,
        Cmd::Shrink {
            model,
            out,
            force,
            keep_edges,
            experts_only,
            models_dir,
        } => {
            let dir = models_dir.unwrap_or_else(default_models_dir);
            let opts = ocak_gguf::shrink::ShrinkOpts { keep_edges, experts_only };
            tokio::task::spawn_blocking(move || shrink::run(&model, &dir, out, force, opts)).await??;
        }
        Cmd::SplitExperts {
            model,
            out,
            sidecar,
            delete_source,
            restore,
        } => {
            tokio::task::spawn_blocking(move || -> Result<()> {
                if restore {
                    if delete_source {
                        anyhow::bail!("--delete-source cannot be combined with --restore");
                    }
                    let dst = out.context("--out is required with --restore")?;
                    let bytes = ocak_engine::disk_expert_store::restore_split_gguf(&model, &dst).map_err(|e| anyhow::anyhow!("{e}"))?;
                    println!(
                        "Restored standalone GGUF: {} ({:.2} GiB)",
                        dst.display(),
                        bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                    );
                } else {
                    let dst = out.unwrap_or_else(|| ocak_engine::disk_expert_store::default_backbone_path(&model));
                    let rep = ocak_engine::disk_expert_store::split_gguf_experts(&model, &dst, sidecar.as_deref(), delete_source)
                        .map_err(|e| anyhow::anyhow!("{e}"))?;
                    let gib = |b: u64| b as f64 / (1024.0 * 1024.0 * 1024.0);
                    println!(
                        "Split complete and verified ({} MoE layers, sidecar {}):",
                        rep.n_moe_layers,
                        if rep.reused_sidecar { "reused" } else { "built" }
                    );
                    println!("  backbone : {} ({:.2} GiB)", rep.backbone_path.display(), gib(rep.backbone_bytes));
                    println!("  sidecar  : {} ({:.2} GiB)", rep.sidecar_path.display(), gib(rep.sidecar_bytes));
                    if rep.deleted_sources.is_empty() {
                        println!(
                            "  total    : {:.2} GiB (original {:.2} GiB untouched; pass --delete-source to remove it after verification)",
                            gib(rep.backbone_bytes + rep.sidecar_bytes),
                            gib(rep.src_bytes)
                        );
                    } else {
                        println!(
                            "  total    : {:.2} GiB (original {:.2} GiB verified & deleted: {} file(s); use --restore to rebuild a standalone GGUF)",
                            gib(rep.backbone_bytes + rep.sidecar_bytes),
                            gib(rep.src_bytes),
                            rep.deleted_sources.len()
                        );
                    }
                }
                Ok(())
            })
            .await??;
        }
        Cmd::Assess {
            model,
            ctx,
            backend,
            vram,
            models_dir,
            json,
            token,
        } => {
            let bk = match backend.as_str() {
                "cpu" => BackendKind::CpuAvx2,
                "hip" => BackendKind::Hip,
                "vk" | "vulkan" => BackendKind::Vulkan,
                other => anyhow::bail!("unknown backend {other:?} (expected vk, hip or cpu)"),
            };
            let dir = models_dir.unwrap_or_else(default_models_dir);
            tokio::task::spawn_blocking(move || {
                let opts = assess::AssessOpts {
                    backend: bk,
                    ctx,
                    vram_gib: vram,
                    json,
                    token,
                };
                assess::run(&model, &dir, opts)
            })
            .await??;
        }
        Cmd::Tokenize { model, text } => {
            let g = ocak_gguf::GgufFile::open(&model)?;
            let tok = ocak_tok::Tokenizer::from_gguf(&g)?;
            println!("{:?}", tok.encode(&text, true, true));
        }
        Cmd::ParityTest {
            model,
            prompt,
            steps,
            min_cos,
            min_cos_ref,
        } => {
            // OCAK_PARITY_CTX: context (and KV size) of both engines, for long-prompt comparisons (default 512).
            let parity_ctx: usize = std::env::var("OCAK_PARITY_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(512);
            let mut eng_vk = NativeEngine::load(
                &model,
                EngineOptions {
                    backend: BackendKind::Vulkan,
                    max_ctx: parity_ctx,
                    kv_pages: parity_ctx / 8,
                },
            )?;
            let mut eng_cpu = NativeEngine::load(
                &model,
                EngineOptions {
                    backend: BackendKind::CpuAvx2,
                    max_ctx: parity_ctx,
                    kv_pages: parity_ctx / 8,
                },
            )?;
            let tokens = eng_vk.tokenizer.encode(&prompt, true, true);
            println!("Prompt: {:?} -> {} tokens: {:?}", prompt, tokens.len(), tokens);

            let l_vk = eng_vk.eval_logits(&tokens)?;
            let l_cpu = eng_cpu.eval_logits(&tokens)?;
            let cos_vk_cpu = cosine_similarity(&l_vk, &l_cpu);
            println!("Vulkan vs CPU AVX2 cosine_sim = {cos_vk_cpu:.6}");
            println!("  VK  top-3: {}", top_k_str(&l_vk, &eng_vk.tokenizer, 3));
            println!("  CPU top-3: {}", top_k_str(&l_cpu, &eng_vk.tokenizer, 3));
            let mut failures: Vec<String> = Vec::new();
            if cos_vk_cpu <= min_cos {
                failures.push(format!("VK vs CPU cosine similarity too low: {cos_vk_cpu}"));
            }

            match eval_with_llama_oracle(&model, &tokens, eng_vk.cfg.n_vocab) {
                Ok(l_ref) => {
                    let cos_vk_ref = cosine_similarity(&l_vk, &l_ref);
                    let cos_cpu_ref = cosine_similarity(&l_cpu, &l_ref);
                    println!("Vulkan vs libllama.so cosine_sim = {cos_vk_ref:.6}");
                    println!("CPU    vs libllama.so cosine_sim = {cos_cpu_ref:.6}");
                    println!("  REF top-3: {}", top_k_str(&l_ref, &eng_vk.tokenizer, 3));
                    if cos_vk_ref <= min_cos_ref {
                        failures.push(format!("VK vs libllama cosine similarity too low: {cos_vk_ref}"));
                    }
                    // Without this check a CPU regression passed whenever Vulkan matched the reference.
                    if cos_cpu_ref <= min_cos_ref {
                        failures.push(format!("CPU vs libllama cosine similarity too low: {cos_cpu_ref}"));
                    }
                }
                Err(e) => println!("libllama oracle skipped: {e}"),
            }
            anyhow::ensure!(failures.is_empty(), "{}", failures.join("; "));

            // Greedy multi-step decode benchmark on RX 6700 XT
            let res = eng_vk.generate(
                &GenRequest {
                    prompt: prompt.into(),
                    parse_special: false,
                    max_tokens: steps,
                    sampler: SamplerParams::greedy(),
                    stop: Vec::new(),
                    json_mode: false,
                    json_schema: None,
                    forced_call: None,
                    logprobs: None,
                    thinking: None,
                    images: Vec::new(),
                    hiddens: None,
                    call_tokens: None,
                },
                |_, _| true,
            )?;
            println!(
                "Greedy {}-step decode on {}: {:?}\n  prefill: {:.1} tok/s | decode: {:.1} tok/s",
                steps,
                eng_vk.backend_name(),
                res.text,
                res.timings.prompt_per_second,
                res.timings.predicted_per_second
            );
        }
        Cmd::KvProbe {
            backend,
            model,
            prompt_file,
            out,
            max_ctx,
        } => {
            let text = std::fs::read_to_string(&prompt_file)?;
            let bk = match backend.as_str() {
                "hip" => BackendKind::Hip,
                "vk" | "vulkan" => BackendKind::Vulkan,
                "cpu" => BackendKind::CpuAvx2,
                other => anyhow::bail!("unknown backend {other:?} (expected vk, hip or cpu)"),
            };
            let mut eng = NativeEngine::load(
                &model,
                EngineOptions {
                    backend: bk,
                    max_ctx,
                    kv_pages: max_ctx / 8,
                },
            )?;
            let tokens = eng.tokenizer.encode(&text, true, true);
            let tokens = &tokens[..tokens.len().min(max_ctx - 8)];
            let mut bytes: Vec<u8> = Vec::new();
            for k in [tokens.len() / 4, tokens.len() / 2, tokens.len() * 3 / 4, tokens.len()] {
                let l = eng.eval_logits(&tokens[..k])?;
                bytes.extend(l.iter().flat_map(|v| v.to_le_bytes()));
                println!("prefix {k} tokens: top-3 {}", top_k_str(&l, &eng.tokenizer, 3));
            }
            std::fs::write(&out, bytes)?;
        }
        Cmd::DepthProbe {
            backend,
            model,
            prompt_file,
            out,
            mut depths,
            steps,
        } => {
            let text = std::fs::read_to_string(&prompt_file)?;
            let bk = match backend.as_str() {
                "hip" => BackendKind::Hip,
                "vk" | "vulkan" => BackendKind::Vulkan,
                "cpu" => BackendKind::CpuAvx2,
                other => anyhow::bail!("unknown backend {other:?} (expected vk, hip or cpu)"),
            };
            depths.sort_unstable();
            let need = depths.last().copied().unwrap_or(0) + steps + 1;
            let max_ctx = (need + 64).next_multiple_of(256);
            let mut eng = NativeEngine::load(
                &model,
                EngineOptions {
                    backend: bk,
                    max_ctx,
                    kv_pages: max_ctx / 16 + 8,
                },
            )?;
            let mut tokens = eng.tokenizer.encode(&text, true, false);
            anyhow::ensure!(tokens.len() >= need, "the text has {} tokens, {need} needed", tokens.len());
            tokens.truncate(need);
            let mut probes = Vec::new();
            let next = tokens.clone();
            eng.eval_at_depths(&tokens, &depths, steps, &mut |pos, l| {
                let max = l.iter().copied().fold(f32::MIN, f32::max) as f64;
                let z = max + l.iter().map(|&v| (v as f64 - max).exp()).sum::<f64>().ln();
                let mut ids: Vec<u32> = (0..l.len() as u32).collect();
                let k = 200.min(ids.len() - 1);
                ids.select_nth_unstable_by(k, |&a, &b| l[b as usize].total_cmp(&l[a as usize]));
                ids.truncate(k);
                ids.sort_by(|&a, &b| l[b as usize].total_cmp(&l[a as usize]));
                let top: Vec<_> = ids.iter().map(|&i| (i, l[i as usize] as f64 - z)).collect();
                probes.push(serde_json::json!({ "pos": pos, "nll": z - l[next[pos + 1] as usize] as f64, "top": top }));
            })?;
            std::fs::write(
                &out,
                serde_json::to_vec(&serde_json::json!({ "tokens": tokens, "probes": probes }))?,
            )?;
        }
        Cmd::MtpTest { model, prompt } => {
            let gf = std::sync::Arc::new(ocak_gguf::GgufFile::open(&model)?);
            let mut eng = NativeEngine::load(
                &model,
                EngineOptions {
                    backend: BackendKind::Vulkan,
                    max_ctx: 256,
                    kv_pages: 32,
                },
            )?;
            let mut mtp = ocak_engine::mtp::MtpDrafter::try_load(gf, eng.cfg.clone(), 256)?
                .ok_or_else(|| anyhow::anyhow!("model has no Qwen3.5 NextN MTP head"))?;
            let tokens = eng.tokenizer.encode(&prompt, true, false);
            let (logits_main, h_main) = eng.eval_logits_and_hidden(&tokens)?;
            let next1 = logits_main
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap_or(0);
            let draft_logits = mtp.draft_logits(&h_main, next1, tokens.len().saturating_sub(1))?;
            let draft2 = draft_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap_or(0);
            let mut ext = tokens.clone();
            ext.push(next1);
            let logits_verify = eng.eval_logits(&ext)?;
            let true2 = logits_verify
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap_or(0);
            println!("Prompt: {prompt:?}");
            println!(
                "  Main trunk next token : {next1} ({:?})",
                eng.tokenizer.token_text(next1).unwrap_or("?")
            );
            println!(
                "  MTP draft +2 token    : {draft2} ({:?})",
                eng.tokenizer.token_text(draft2).unwrap_or("?")
            );
            println!(
                "  Main trunk +2 verify  : {true2} ({:?}) | match={}",
                eng.tokenizer.token_text(true2).unwrap_or("?"),
                draft2 == true2
            );
        }
        Cmd::Asr {
            file,
            model,
            mmproj,
            wav,
            language,
            timestamps,
            backend,
        } => {
            let file = file.or(wav).ok_or_else(|| anyhow::anyhow!("no audio file given"))?;
            let model = model.unwrap_or_else(|| default_models_dir().join("Qwen3-ASR-1.7B/Qwen3-ASR-1.7B-Q8_0.gguf"));
            let mmproj = mmproj.or_else(|| ocak_engine::audio::asr::find_mmproj(&model));
            let bk = match backend.as_str() {
                "cpu" => BackendKind::CpuAvx2,
                "hip" => BackendKind::Hip,
                "vk" | "vulkan" => BackendKind::Vulkan,
                other => anyhow::bail!("unknown backend {other:?} (expected vk, hip or cpu)"),
            };
            let bytes = std::fs::read(&file)?;
            let ext = file.extension().and_then(|e| e.to_str());
            let samples = ocak_engine::audio::decode::decode_audio_mono_16k_hinted(&bytes, ext)?;
            let t0 = std::time::Instant::now();
            let mut asr = ocak_engine::audio::asr::AsrEngine::load(&model, mmproj.as_deref(), bk)?;
            let load = t0.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            let r = asr.transcribe(&samples, language.as_deref())?;
            let took = t1.elapsed().as_secs_f64();
            if let Some(report) = ocak_vk::take_gpu_profile_report() {
                eprintln!("{report}");
            }
            if timestamps && !r.segments.is_empty() {
                for s in &r.segments {
                    println!("[{:7.2} - {:7.2}] {}", s.start, s.end, s.text);
                }
            } else {
                println!("{}", r.text);
            }
            eprintln!(
                "{:.1} s of audio in {took:.2} s ({:.0}x real time, {}, loaded in {load:.1} s){}",
                r.duration,
                r.duration as f64 / took.max(1e-3),
                asr.backend_name(),
                r.language.map(|l| format!(", language: {l}")).unwrap_or_default(),
            );
        }
        Cmd::Tts {
            text,
            file,
            model,
            mmproj,
            voice,
            speed,
            out,
            phonemes,
            voices,
        } => {
            use ocak_engine::audio::tts::{list_voices_for, wav, Mp3, TtsEngine};
            let model = match model {
                Some(m) => m,
                None => ocak_gguf::catalog::scan(&[default_models_dir()])
                    .into_iter()
                    .find(|e| e.is_tts())
                    .map(|e| e.path)
                    .ok_or_else(|| anyhow::anyhow!("no text-to-speech model in the models folder; `--model` names one"))?,
            };
            if voices {
                for v in list_voices_for(&model, mmproj.as_deref())? {
                    println!("{v}");
                }
                return Ok(());
            }
            anyhow::ensure!((0.25..=4.0).contains(&speed), "--speed goes from 0.25 to 4");
            let text = match file {
                Some(f) => std::fs::read_to_string(&f).with_context(|| format!("cannot read {}", f.display()))?,
                None => text.unwrap_or_default(),
            };
            let t0 = std::time::Instant::now();
            let mut tts = TtsEngine::load(&model, mmproj.as_deref())?;
            let load = t0.elapsed().as_secs_f64();
            let voice = match &voice {
                Some(v) => tts
                    .find_voice(v)
                    .ok_or_else(|| anyhow::anyhow!("no voice `{v}`; `--voices` lists them"))?,
                None => tts.default_voice(),
            }
            .to_string();
            let t1 = std::time::Instant::now();
            let mut samples = Vec::new();
            let mut first = None;
            let each = |part: Vec<f32>| {
                first.get_or_insert(t1.elapsed().as_secs_f64());
                samples.extend(part);
                true
            };
            if phonemes {
                tts.speak_phonemes(&text, &voice, speed, each)?;
            } else {
                tts.speak(&text, &voice, speed, false, each)?;
            }
            let took = t1.elapsed().as_secs_f64();
            anyhow::ensure!(!samples.is_empty(), "there is nothing to speak in the text");
            let mp3 = out.extension().is_some_and(|e| e.eq_ignore_ascii_case("mp3"));
            let bytes = if mp3 { Mp3::file(&samples) } else { wav(&samples) };
            std::fs::write(&out, bytes).with_context(|| format!("cannot write {}", out.display()))?;
            let secs = samples.len() as f64 / TtsEngine::SAMPLE_RATE as f64;
            eprintln!(
                "{}: {secs:.1} s of speech in {took:.2} s ({:.1}x real time, first sound after {:.2} s, {voice}, loaded in {load:.1} s)",
                out.display(),
                secs / took.max(1e-3),
                first.unwrap_or(took),
            );
        }
        Cmd::CountTest {
            models_dir,
            model,
            backend,
        } => {
            let models_dir = models_dir.unwrap_or_else(default_models_dir);
            let bk = match backend.as_str() {
                "cpu" => BackendKind::CpuAvx2,
                "hip" => BackendKind::Hip,
                "vk" | "vulkan" => BackendKind::Vulkan,
                other => anyhow::bail!("unknown backend {other:?} (expected vk, hip or cpu)"),
            };
            let targets: Vec<PathBuf> = if let Some(m) = model {
                vec![m]
            } else {
                [
                    "Qwen3.5-4B-Q4_K_M.gguf",
                    "LFM3-1.7B-AD-Q6_K.gguf",
                    "LFM2.5-2.6B-Q4_K_M.gguf",
                    "minicpm5-2b-abliterated-Q4_K_M.gguf",
                    "Qwopus3.5-9B-coder-Exp-Q4_K_M.gguf",
                    "RVN-IQ2_S-mtp.gguf",
                    "Xing4.0-29B-A4B-IQ3_XXS.gguf",
                    "Inkling-2-Mini-UD-Q4_K_XL.gguf",
                ]
                .iter()
                .map(|f| models_dir.join(f))
                .collect()
            };
            let make_prompt = |n: usize| -> String {
                let nums: Vec<String> = (1..=n).map(|i| i.to_string()).collect();
                format!("Counting: {},", nums.join(", "))
            };
            println!("{:<36} {:<16} {:<16}", "MODEL", "N=20 (exp 21)", "N=120 (exp 121)");
            let mut failed = 0usize;
            let mut fell_back = 0usize;
            let vram_free = || {
                ocak_engine::amd_gpu_in_use(bk)
                    .map(|d| d.telemetry())
                    .map_or(0, |t| t.effective_free_bytes())
            };
            let free_at_start = vram_free();
            for path in targets {
                let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("?").to_string();
                if !path.exists() {
                    println!("{:<36} {:<16} {:<16}", name, "SKIP", "SKIP");
                    continue;
                }
                let mut eng = NativeEngine::load(
                    &path,
                    EngineOptions {
                        backend: bk,
                        max_ctx: 1024,
                        kv_pages: 128,
                    },
                )?;
                // A HIP request loads on Vulkan when free VRAM is short: such a row tests Vulkan, so say so.
                let fallback = bk == BackendKind::Hip && !eng.backend_name().starts_with("HIP");
                if fallback {
                    fell_back += 1;
                }
                let mut row = Vec::new();
                for n in [20usize, 120usize] {
                    let prompt = make_prompt(n);
                    let exp = (n + 1).to_string();
                    let gr = eng.generate(
                        &GenRequest {
                            prompt: prompt.into(),
                            parse_special: false,
                            max_tokens: 6,
                            sampler: SamplerParams {
                                temperature: 0.0,
                                ..Default::default()
                            },
                            stop: Vec::new(),
                            json_mode: false,
                            json_schema: None,
                            forced_call: None,
                            logprobs: None,
                            thinking: None,
                            images: Vec::new(),
                            hiddens: None,
                            call_tokens: None,
                        },
                        |_, _| true,
                    )?;
                    let got = gr.text.trim_start().to_string();
                    let ok = got.starts_with(&exp);
                    if !ok {
                        failed += 1;
                    }
                    let preview: String = got.replace('\n', "\\n").chars().take(10).collect();
                    row.push(format!("{} ({preview:?})", if ok { "PASS" } else { "FAIL" }));
                }
                let note = if fallback {
                    "  (ran on Vulkan: not enough free VRAM for HIP)"
                } else {
                    ""
                };
                println!("{:<36} {:<16} {:<16}{note}", name, row[0], row[1]);
                drop(eng);
                if bk == BackendKind::Hip {
                    // The driver frees VRAM with a delay (sometimes seconds, then all at once) and the next model's HIP
                    // placement checks free VRAM: wait until it is back near what was free before the first model.
                    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
                    while vram_free() + (256 << 20) < free_at_start && std::time::Instant::now() < deadline {
                        std::thread::sleep(std::time::Duration::from_millis(250));
                    }
                }
            }
            if fell_back > 0 {
                eprintln!("count-test: {fell_back} model(s) ran on Vulkan instead of HIP (free VRAM): HIP was not checked for them");
            }
            if failed > 0 {
                anyhow::bail!("{failed} counting parity check(s) failed");
            }
        }
        Cmd::Bench {
            models_dir,
            filter,
            prompt_tokens,
            decode_tokens,
            backend,
        } => {
            let models_dir = models_dir.unwrap_or_else(default_models_dir);
            let bk = match backend.as_str() {
                "cpu" => BackendKind::CpuAvx2,
                "hip" => BackendKind::Hip,
                "vk" | "vulkan" => BackendKind::Vulkan,
                other => anyhow::bail!("unknown backend {other:?} (expected vk, hip or cpu)"),
            };
            let mut entries: Vec<_> = scan(&[models_dir])
                .into_iter()
                .filter(|e| {
                    !e.is_mmproj
                        && ocak_engine::is_native_arch(&e.arch)
                        && filter.as_deref().is_none_or(|f| e.id.to_lowercase().contains(&f.to_lowercase()))
                })
                .collect();
            // The scan follows symlinks (e.g. a stages/ directory linking to the same files):
            // bench each underlying file once.
            let mut seen = std::collections::HashSet::new();
            entries.retain(|e| seen.insert(std::fs::canonicalize(&e.path).unwrap_or_else(|_| e.path.clone())));
            entries.sort_by_key(|e| e.size_bytes);
            if entries.is_empty() {
                anyhow::bail!("no matching native GGUF models found");
            }
            // Deterministic prompt (~prompt_tokens tokens)
            let count_n = (prompt_tokens / 3).max(16);
            let nums: Vec<String> = (1..=count_n).map(|i| i.to_string()).collect();
            let prompt = format!("Counting: {},", nums.join(", "));

            println!("| Model | Arch | Size | Load (ms) | Prefill (tok/s) | Decode (tok/s) | MTP |");
            println!("|---|---|---:|---:|---:|---:|---|");
            let _ = std::io::stdout().flush();

            // A context that holds the requested prompt (the engine trims a longer one from the front): 2048 was fixed
            // before, so `--prompt-tokens 8192` silently measured a 2040-token prefill.
            let max_ctx = (prompt_tokens + decode_tokens + 64).max(2048);
            for e in entries {
                let t0 = Instant::now();
                let kv_pages = if e.size_bytes > 8 * 1024 * 1024 * 1024 { 128 } else { 256 };
                let kv_pages = kv_pages.max(max_ctx.div_ceil(16));
                let eng_res = NativeEngine::load(
                    &e.path,
                    EngineOptions {
                        backend: bk,
                        max_ctx,
                        kv_pages,
                    },
                );
                let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let mut eng = match eng_res {
                    Ok(eng) => eng,
                    Err(err) => {
                        println!(
                            "| {} | {} | {:.2} GiB | ERR | - | - | {} |",
                            e.id,
                            e.arch,
                            e.size_bytes as f64 / (1u64 << 30) as f64,
                            err
                        );
                        continue;
                    }
                };
                let gr = eng.generate(
                    &GenRequest {
                        prompt: prompt.as_str().into(),
                        parse_special: false,
                        max_tokens: decode_tokens,
                        sampler: SamplerParams::greedy(),
                        stop: Vec::new(),
                        json_mode: false,
                        json_schema: None,
                        forced_call: None,
                        logprobs: None,
                        thinking: None,
                        images: Vec::new(),
                        hiddens: None,
                        call_tokens: None,
                    },
                    |_, _| true,
                )?;
                let mtp_col = if gr.timings.mtp_drafted > 0 {
                    format!(
                        "{}/{} ({:.0}%)",
                        gr.timings.mtp_accepted,
                        gr.timings.mtp_drafted,
                        100.0 * gr.timings.mtp_accepted as f64 / gr.timings.mtp_drafted as f64
                    )
                } else {
                    "-".to_string()
                };
                println!(
                    "| {} | {} | {:.2} GiB | {:.0} | {:.1} | {:.1} | {} |",
                    e.id,
                    e.arch,
                    e.size_bytes as f64 / (1u64 << 30) as f64,
                    load_ms,
                    gr.timings.prompt_per_second,
                    gr.timings.predicted_per_second,
                    mtp_col
                );
                let _ = std::io::stdout().flush();
                drop(eng);
                if let Some(report) = ocak_vk::take_gpu_profile_report() {
                    eprintln!("{report}");
                }
            }
        }
        Cmd::Pull {
            spec,
            models_dir,
            token,
            drafter,
        } => {
            let dir = models_dir.unwrap_or_else(default_models_dir);
            let model = hf::pull(&spec, &dir, token.clone())?;
            match hf::pull_drafter(&spec, &model, &dir, token, drafter) {
                // The model itself is there: a failed look for its drafter is no error unless it was asked for.
                Err(e) if !drafter => eprintln!("(could not check for a drafter: {e:#})"),
                r => r?,
            }
        }
        Cmd::Chat {
            model,
            addr,
            system,
            api_key,
            models_dir,
            max_ctx,
            max_tokens,
            temp,
        } => {
            let models_dir = Some(models_dir.unwrap_or_else(default_models_dir));
            chat::run(chat::ChatOpts {
                addr,
                model,
                system,
                api_key,
                models_dir,
                max_ctx,
                max_tokens,
                temperature: temp,
            })?;
        }
        Cmd::Top { addr, api_key } => {
            top::run(top::TopOpts { addr, api_key }).await?;
        }
        Cmd::Connect {
            tool,
            model,
            addr,
            api_key,
            context,
            global,
            dry_run,
            remove,
            models_dir,
        } => {
            let models_dir = models_dir.unwrap_or_else(default_models_dir);
            // ureq is blocking; keep it off the async runtime's worker threads.
            tokio::task::spawn_blocking(move || {
                connect::run(connect::ConnectOpts {
                    tool,
                    addr,
                    model,
                    api_key,
                    context,
                    global,
                    dry_run,
                    remove,
                    models_dir,
                })
            })
            .await??;
        }
    }
    Ok(())
}

fn inspect_backend(arch: &str) -> &'static str {
    if ocak_gguf::catalog::is_tts_arch(arch) || ocak_gguf::catalog::is_encoder_arch(arch) {
        "native-cpu"
    } else if ocak_engine::is_native_arch(arch) || ocak_gguf::catalog::is_speech_arch(arch) {
        "native-vk"
    } else {
        "bridge-llama"
    }
}

#[cfg(test)]
mod tests {
    use super::inspect_backend;

    #[test]
    fn inspect_backend_matches_server_engine_routing() {
        assert_eq!(inspect_backend("llama"), "native-vk");
        assert_eq!(inspect_backend("whisper"), "native-vk");
        assert_eq!(inspect_backend("parakeet"), "native-vk");
        assert_eq!(inspect_backend("cohere_v2"), "native-vk");
        assert_eq!(inspect_backend("kokoro"), "native-cpu");
        assert_eq!(inspect_backend("bert"), "native-cpu");
        assert_eq!(inspect_backend("nomic-bert"), "native-cpu");
        assert_eq!(inspect_backend("unknown-arch"), "bridge-llama");
    }
}
