# Ocak

**Ocak** (Turkish: *hearth, forge*) is an LLM inference engine and API server written from
scratch in Rust. It runs GGUF models on the GPU through its own **Vulkan compute** kernels — no
CUDA, ROCm or llama.cpp needed to build or run — with an optional **HIP** backend and an x86-64
CPU fallback. It serves OpenAI- and Anthropic-compatible APIs, so tools like the OpenAI SDKs,
Open WebUI or Claude Code can use local models directly.

It runs on ordinary graphics cards from AMD, NVIDIA and Intel, on Linux and Windows: tested on AMD RDNA1,
RDNA2, RDNA3 and RDNA4 (RX 5500 XT, RX 6700 XT, 6900 XT, 7600 XT, 9060 XT), NVIDIA (GTX 750 Ti, RTX 3080 Ti,
RTX 5060) and Intel Iris Xe. It runs models from 0.6B to 95B parameters, including Mixture-of-Experts models
larger than the card's VRAM.

## Demo

*`Qwen4-35B-A3B` (`UD-IQ4_XS`, 29.8 GiB) running live in Ocak's built-in Web UI on a 12 GB RX 6700 XT (~71 tok/s with lossless native MTP, Markdown tables, offline MathML LaTeX, and live GPU telemetry):*

https://github.com/user-attachments/assets/a656eda9-a26e-41b3-9249-a7a4ffdd46f0

## Highlights

- **Qwen4-35B-A3B on a 12 GB GPU.** Runs the 30–33 GiB MoE model out of the box with zero manual
  layer tuning: **~78–84 tok/s decode** (`UD-IQ4_XS`, lossless native MTP), **784–948 tok/s prefill**,
  and up to **531k tokens of Q8 KV context** on an RX 6700 XT 12 GB (automatic VRAM expert
  budgeting, VRAM expert caches, GPU PLE, raw indexer keys in GTT, image input, prefix reuse) —
  and **880–960 tok/s prefill** on an RX 7600 XT 16 GB (Windows 11).
- **Own GPU kernels.** 130+ GLSL compute shaders (int8 dot-product matmuls, flash attention,
  split-K decode attention, fused norms, MoE dispatch) driven through raw Vulkan (`ash`). One
  or two GPU submits per generated token.
- **Wide model support.** 50 architectures: dense, mixture-of-experts, hybrid (Gated DeltaNet, Mamba2, short convolutions) and
  looped models, with image, audio and speech input, and speech output ([list](#supported-models)). 25 weight formats on the GPU, from `F32`
  down to `Q2_0`, 1.58-bit `PTQ1_0` and `MXFP4`.
- **Speculative decoding.** Native NextN MTP draft heads (Qwen, GigaChat 4), DFlash / DFlash-2 block-diffusion drafters (Muse Glimmer, LFM3 1.7B), DSpark drafters (MiniCPM5, LFM3, Spark X2.6), and lossless prompt-lookup (including adaptive `3–7`-token drafting on pure-attention models and lossless Mamba-2 state rollback on Nemotron-H / Cascade-3 / Bolt), all verified to be lossless (greedy output is identical with speculation on and off, and sampled DFlash-2 uses exact rejection sampling).
- **Long contexts on a 12 GB card.** Paged 8-bit, Hadamard-rotated 4-bit (`OCAK_KV_QUANT=hq4` / `hk8v4`, `-44%` / `-22%` KV VRAM with `2.5–3.0×` lower KL than plain `q4`), and ultra-compact Hadamard 4-bit K / 2-bit V (`OCAK_KV_QUANT=hk4v2`, `-56%` KV VRAM / `2.25×` smaller than `q8`, `4×` smaller than FP16) KV cache on both Vulkan and HIP, radix-tree prefix reuse, mid-generation context shifting (`OCAK_CONTEXT_SHIFT`), optional KV
  in system RAM, and MoE experts spilled to host memory with automatic VRAM budgeting. Gemma 3/4
  sliding-window layers use a small per-sequence ring instead of a full-context pool (Gemma 4 12B
  runs 31k+ tokens on 12 GB; `OCAK_SWA_POOL=0` disables it), and Qwen4-35B-A3B reaches up to
  531k tokens (Q8 KV) on 12 GB with raw indexer keys in GTT.
- **API server.** OpenAI chat / responses / completions / embeddings / audio, reranking, typed decisions (`/v1/systemone`), Anthropic Messages (with prompt-cache usage reporting: `cache_read_input_tokens` / `cache_creation_input_tokens` and OpenAI `prompt_tokens_details.cached_tokens`), streaming, document attachments
  (PDF, Office, OpenDocument, EPUB, RTF, HTML, text), tool calling (incl. forced `tool_choice`), JSON mode, reasoning budgets, continuous batching of
  up to 8 requests, Prometheus metrics, a web dashboard and a terminal monitor.
- **Web UI.** Chat with streaming, image / audio / document attachments and a microphone, a model menu, per-model
  sampling settings, a live GPU dashboard, and a Download page for GGUF models from Hugging Face.
- **Power aware.** Unloads idle models and releases the GPU (RX 6700 XT back to ~29 W idle),
  reloading in a few hundred milliseconds on the next request.

## Supported models

**50 model architectures run natively**, from 0.6B models for old laptops to a 95B mixture-of-experts on a 12 GB card with 32 GB of RAM:

| | Models |
| :--- | :--- |
| **Qwen** | Qwen4 35B 🖼️ · Qwen3.8 27B 🖼️ · Qwen3.5 (4B, 35B, 122B) 🖼️ · Qwen3 (0.6B-32B, 30B-A3B) · Qwen3-VL 🖼️ · Qwen3-ASR 🎤 · Qwen2.5-VL 🖼️ · Qwen2.5, Qwen2 |
| **Agnes AI** | Agnes 3.1 Flash 🖼️ |
| **Google** | Gemma 4 (E2B, E4B, 12B, 26B, 31B) 🖼️ 🎤 · DiffusionGemma 26B · Gemma 3 🖼️ · Gemma 2 |
| **Meta** | Muse Glimmer 1.5 30B 🖼️ · Llama |
| **OpenAI** | gpt-oss 20B, 120B · Whisper (tiny to large-v3-turbo) 🎤 |
| **NVIDIA** | Nemotron 3 Nano 30B · Nemotron 3.5 Bolt 74B · Cascade-3 30B · Nemotron-H dense (untested) · Dory 2.0 4B · Nemotron-Labs-Diffusion 3B, 8B · Parakeet TDT 0.6B v3 🎤 |
| **Mistral** | Mistral 5 / NemoChonk Nano 95B · Mistral Small 3.1, 3.2 · Ministral 3 · Devstral |
| **Liquid AI** | LFM3 1.7B · LFM2.5 (2.6B, 8B-A1B, 24B-A2B) |
| **DeepSeek, GLM, Kimi** | DeepSeek V2, V3, R1 · GLM-4 to GLM-4.7, GLM-4.7-Flash · Kimi-K2 |
| **IBM** | Granite 4.2 (3B, 8B, 30B), 4.1, 4.0 (350M, 1B, Micro and the Mamba2 hybrids up to H-Tiny, H-Small), 3.x |
| **Embeddings and rerankers** | Qwen3-Embedding, Qwen3-Reranker · BGE, bge-m3, bge-reranker-v2-m3 · MiniLM · Nomic Embed · EmbeddingGemma 1, 2 · Granite Embedding |
| **Decision models** | Liquid d1 2B · T-Decision 2B · pplx-decider · Nemotron 3.5 Decision 8B |
| **And more** | Kokoro 82M 🔊 · Cohere Transcribe 2.0 🎤 · Mellum 2.1 12B · Hy-MT2 1.8B, 7B, 30B (translation) · Ling 3.0 tiny · GigaChat 4 37B · Raon-1 mini · ZAYA1, ZAYA1.5 8B · Flint 1.1 40B · SenseNova Loop 9B · Relic-Y2K 20B · Spark X2.5, X2.6 · MiniCPM5 · MiniCPM-o 5.5 🖼️🎤🎬 · Phi-3, 3.5, 4 · SmolLM3 · OLMo 2 · Bienenelfe · Xing4.0 · Inkling-2-Mini, Neutrino-2 🖼️ · Nanbeige4.3 · Ornith · RVN · Ternary-Bonsai |

🖼️ image input · 🎤 audio input (in chats: Gemma 4 E2B, E4B, 12B and MiniCPM-o 5.5) · 🎬 video input · 🔊 text to speech (MiniCPM-o 5.5 speaks its own replies and can hold a [live conversation](docs/SERVER.md#live-conversation), with tools and OpenAI's Realtime API)

**[All models in detail](docs/MODELS.md)**: sizes, backends, speeds and what is untested. Fine-tunes of these models work too,
and other architectures can be served through a managed `llama-server` bridge.

## Performance

RX 6700 XT, Vulkan backend, `ocak bench --prompt-tokens 512 --decode-tokens 64` with the defaults
(MTP and prompt lookup on; decode measured after the 512-token prompt; full tables, HIP numbers and method in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md)):

| Model | Size | Prefill (tok/s) | Decode (tok/s) |
| :--- | ---: | ---: | ---: |
| **Qwen4-35B-A3B UD-IQ4_XS** (MoE, experts in VRAM + host, MTP) | 29.8 GiB | **892** | **101** |
| LFM3-1.7B Q6_K | 1.5 GiB | 4959 | 195 |
| MiniCPM5-2B Q4_K_M | 1.5 GiB | 3437 | 184 |
| MiniCPM5-15B-A2.5B Q4_K_M (MoE) | 8.5 GiB | 2453 | 158 |
| Qwen3.5-4B Q4_K_M | 2.6 GiB | 2275 | 106 |
| Gemma 4 E4B Q4_K_M | 4.6 GiB | 1893 | 90 |
| gpt-oss-20b Q4_K_M (MoE) | 10.8 GiB | 1683 | 109 |
| Neutrino-2 (26B MoE compressed to 1.5 bits), with its draft head | 4.9 GiB | 1386 | 67, with drafts 86-125 |
| Ornith-1.5-9B Q4_K_M (with MTP, 2026-12-14) | 5.4 GiB | 1122 | 122 |
| Xing4.0-29B-A4B IQ3_M (MoE) | 12.9 GiB | 1054 | 56 |
| Nemotron-Labs-Cascade-3-30B-A3B IQ4_XS (MoE, VRAM + host) | 17.0 GiB | 1074 | 89 |
| Qwen3-30B-A3B Q4_K_M (MoE, VRAM + host) | 17.3 GiB | 977 | 91 |
| GigaChat4-37B-A4B Q4_K_M (MoE, VRAM + host) | 21.7 GiB | 796 | 49 |
| GLM-4.7-Flash IQ4_XS (MoE, VRAM + host) | 15.2 GiB | 809 | 63 |
| Raon-1 mini Q4_K_M (MoE, VRAM + host) | 18.3 GiB | 746 | 70 |
| Flint 1.1 40B Q4_K_M (MoE, VRAM + host) | 21.8 GiB | 676 | 83 |
| Inkling-2-Mini Q4_K_XL (MoE) | 16.4 GiB | 499 | 47 |
| Qwen3.8-27B UD-IQ2_S (2026-12-14) | 7.8 GiB | 358 | 36 |
| Muse Glimmer 1.5 30B Q4_K (dense, larger than VRAM, DFlash-2) | 14.6 GiB | 272 | 35 |
| NemoChonk-Nano-95B-A7B IQ2_S (MoE, VRAM + host + CPU) | 26.8 GiB | 165 | 40 |

Against llama.cpp's Vulkan backend on the same card (speculative decoding off; full tables and method in
[docs/COMPARISON.md](docs/COMPARISON.md)), Ocak's prefill is 16-21% faster on Qwen3.5-family hybrid models
(67% on Qwen3.8-27B Q2_K; Qwen3.8-27B IQ2_S: 358 vs 261 tok/s prefill, 36 vs 30 tok/s decode) and
ahead on LFM3 (+16-18%) and LFM2.5 (+2-4%), while MiniCPM5-2B Q4_K_M is within ~4% (3252-3273 vs 3398 tok/s);
small-model decode is within ±5% (ahead on LFM3, LFM2.5, Qwen3.5-4B; -5% on MiniCPM5-2B). On Qwen4-35B-A3B (33.5 GiB, experts
split between VRAM and host memory) llama.cpp's best `--n-cpu-moe` settings reach 423 tok/s prefill and 36 tok/s decode, each at a
different setting, against Ocak's 567-582 and 76-79 with no tuning.

Smaller Qwen4 quantizations are faster on a 12 GB card (Unsloth's UD-IQ4_XS decodes about 25% faster than Q4_K_M, UD-IQ3_XXS 30% and 2-3x on a smaller VRAM budget); see the table in [docs/COMPARISON.md](docs/COMPARISON.md).

## Quickstart

### Prebuilt binaries

One-line install of the latest release (checks `SHA256SUMS.txt`; set `OCAK_VERSION=v0.22.1` to
pin a version or `OCAK_INSTALL_DIR` to choose the folder):

```bash
# Linux x86_64: installs ocak and ocakd into ~/.local/bin
curl -fsSL https://raw.githubusercontent.com/Mechres/ocak/master/install.sh | sh
```

```powershell
# Windows x86_64: installs into %LOCALAPPDATA%\Programs\Ocak and adds it to your PATH
irm https://raw.githubusercontent.com/Mechres/ocak/master/install.ps1 | iex
```

Later, `ocak update` installs the newest release over it (`ocak update --check` only looks).

Or download the `x86_64` archive for Linux (`.tar.gz`) or Windows (`.zip`) yourself from
[GitHub Releases](https://github.com/Mechres/ocak/releases) (`SHA256SUMS.txt` is attached to each
release). Running the prebuilt binaries only requires a Vulkan 1.3 driver (or `--backend cpu`); no
Rust toolchain or shader compiler is needed.

```bash
tar -xzf ocak-*-x86_64-linux.tar.gz
./ocak hw
```

### Nix and NixOS

`nix run github:Mechres/ocak -- hw` runs Ocak without installing it. For a system service on NixOS, add the flake
`github:Mechres/ocak` to your inputs, `ocak.nixosModules.default` to your modules, and:

```nix
services.ocak = {
  enable = true;
  settings.max-ctx = 32768; # any ocakd option
};
```

Models go into `/var/lib/ocak/models`; restart `ocakd` after copying files there.

### Build from source

Requirements: Rust (stable), a Vulkan 1.3 driver, and `glslc` or `glslangValidator` (see
[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) for details and the optional HIP backend). On Ubuntu 22.04 and 24.04
the packaged shader compilers are too old: use `glslc` from the [Vulkan SDK](https://vulkan.lunarg.com/).

```bash
git clone https://github.com/Mechres/ocak.git
cd ocak
cargo build --release
```

The binaries are written to `./target/release/ocak` and `./target/release/ocakd`.

### First steps

The examples call `ocak` from your PATH, as the installers set it up; run `ocak` from an
extracted archive or `./target/release/ocak` after building.

Without a model yet, run `ocak chat`, or start `ocakd` and open <http://127.0.0.1:8090>: both offer two or three
tested models that suit your graphics card, RAM and free disk space, and download the one you pick.

```bash
# Get a model from Hugging Face into ~/models (owner/repo[:QUANT], default Q4_K_M;
# a split GGUF, -00001-of-0000N, comes with all its parts). Run it again to check the file: a damaged one is replaced
ocak pull unsloth/Qwen3-4B-GGUF
# With the model's drafter, a small helper for faster answers, where the repository has one
ocak pull meta-models/Muse-Glimmer-1.5-30B-GGUF --drafter

# Chat in the terminal (starts a private ocakd if none is running;
# /help lists commands, Ctrl+C stops a reply, a line ending in \ continues)
ocak chat Qwen3-4B

# What does Ocak see?
ocak hw
ocak inspect --models-dir ~/models

# Will it fit? VRAM/RAM split, KV cache and the context a load gets, without loading it
# (--ctx N, --backend vk|hip|cpu, --vram GiB to plan for another card, --json)
ocak assess Qwen3-30B-A3B --ctx 32768
# Before downloading: reads only the header from Hugging Face
ocak assess unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M

# A dense model a little too large for the GPU: make a 3-bit copy next to it. Faster once it fits, for some loss of
# quality (Muse Glimmer 30B on 12 GB: 6.8 -> 27.6 tok/s, about 7 % higher perplexity than its Q4)
ocak shrink Muse-Glimmer-1.5-30B-INT4-Q4_K

# One question, no server: the answer goes to stdout, thinking and speeds to stderr
ocak run --model ~/models/Qwen3.5-4B-Q4_K_M.gguf --prompt "Explain entropy in two sentences."
# About a file, or piped text; --no-think answers directly, --raw sends the text without the chat format
ocak run --model ~/models/Qwen3.5-4B-Q4_K_M.gguf --prompt-file notes.txt --prompt "Summarize this."
git log -5 | ocak run --model ~/models/Qwen3.5-4B-Q4_K_M.gguf --prompt-file - --prompt "What changed?" --no-think

# Start the server
ocakd --models-dir ~/models --port 8090
```

Then point any OpenAI-compatible client at `http://127.0.0.1:8090/v1` or open the dashboard at
`http://127.0.0.1:8090/ui`. `ocak connect` (v0.15.0 and newer) writes the
settings for coding agents:

```bash
ocak connect claude --model Qwen3.5-4B   # Claude Code, in ./.claude/settings.local.json (--global: ~/.claude)
ocak connect opencode                    # OpenCode: adds an "ocak" provider with your models
ocak connect pi                          # Pi: same, in ~/.pi/agent/models.json
ocak connect claude --remove             # undo
```

It reads the models and context size from the running server (or your models folder), keeps
everything else in the file, and saves a `.ocak-backup` copy before the first change. Use
`--dry-run` to see the result first. Codex is not supported (it needs the Responses API).

### Windows

Windows builds target the **Vulkan** and **CPU** backends. Verified on Windows 11 (Vulkan 1.3)
with **NVIDIA GeForce RTX 3080 Ti** (Qwen3-4B Q4_K_M decodes at 160 tok/s; server, web UI,
chat and streaming work), **AMD Radeon RX 7600 XT 16 GB** (RDNA3, including Qwen4-35B-A3B MoE
with dynamic VRAM budgeting), and community-tested **AMD Radeon RX 6900 XT 16 GB** (RDNA2,
Qwen4-35B-A3B at 1.4K tok/s prefill and 96–119 tok/s decode at 32K–60K context) and **AMD Radeon
RX 5500 XT 8 GB** (RDNA1, `gfx1012`: Vulkan 1.4, greedy output the same as the CPU reference
up to near-ties on three small models, `count-test` passes with every `OCAK_KV_QUANT` layout; the experimental
Windows HIP path loads on `gfx1012` too, see docs/BENCHMARKS.md). Prebuilt `.zip` files are attached to GitHub Releases; to build
from source install the [Vulkan SDK](https://vulkan.lunarg.com/) (for `glslangValidator`) and
run `cargo build --release`.

```powershell
.\ocak.exe hw
.\ocakd.exe --models-dir C:\models --port 8090
```

- The Vulkan backend needs a Vulkan 1.3 GPU with `shaderInt8` and 8-bit storage
  support (check with `vulkaninfo`). Older cards without fp16 arithmetic (`shaderFloat16`),
  such as NVIDIA Maxwell (GTX 750 Ti), work too, but not with Qwen4.
- Use the Vulkan backend: it is the default and the faster one for most models. The HIP backend is
  developed on Linux; on Windows it looks for ROCm's DLLs (`OCAK_HIP_DIR`, `HIP_PATH`), but that is
  experimental, and without them Ocak uses Vulkan.
- NVIDIA cards show live load, memory, temperature and power on Windows as on Linux (read from
  the driver). For AMD and Intel cards on Windows these readings are not available yet.
- Config and caches live under `%USERPROFILE%` (used in place of `$HOME`).
- Please report problems with your GPU/driver in a GitHub issue.

## Documentation

| Document | Contents |
| :--- | :--- |
| [docs/SERVER.md](docs/SERVER.md) | API endpoints, client compatibility, tool calling, JSON mode, security, monitoring, running as a service |
| [docs/CONFIGURATION.md](docs/CONFIGURATION.md) | `ocakd` / `ocak` options, model presets, environment variables |
| [docs/MODELS.md](docs/MODELS.md) | Every supported architecture, its features, backends and limits |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Crates, backends, KV cache, speculative decoding, batching, power management |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | Full Vulkan and HIP numbers, how to measure |
| [docs/COMPARISON.md](docs/COMPARISON.md) | End-to-end comparison with llama.cpp (both commit ids, method, results) |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | Building, testing, GPU checks before pushing, CI |
| [docs/PERFORMANCE.md](docs/PERFORMANCE.md) | Performance work log: what was tried, what helped, what did not |

## Community

- **Questions and help:** [Discussions → Q&A](https://github.com/Mechres/ocak/discussions/categories/q-a)
- **Model and feature requests:** [Model architecture & feature requests](https://github.com/Mechres/ocak/discussions/20)
- **Benchmarks on your GPU:** [Share your GPU & ocak bench results](https://github.com/Mechres/ocak/discussions/19)
- **Bugs:** [Issues](https://github.com/Mechres/ocak/issues), with your `ocak hw` and `ocak --version` output
- **Pull requests:** [CONTRIBUTING.md](CONTRIBUTING.md)
- **Security problems:** report privately, see [SECURITY.md](SECURITY.md)

## License

MIT — see [LICENSE](LICENSE). Code adapted from other projects is listed in [THIRD_PARTY.md](THIRD_PARTY.md). Release
packages list the licences of the included Rust crates and of that code in `THIRD-PARTY-LICENSES.txt`.
