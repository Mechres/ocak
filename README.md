# Ocak

**Run AI models on your own computer. One install, no CUDA or ROCm, no setup.**

Ocak (Turkish for *hearth* or *forge*) is a local AI app and server in one. Install it, open the web page, pick a model that
suits your PC, and chat. It works with ordinary AMD, NVIDIA and Intel graphics cards on Linux and Windows, and without
a graphics card too, only slower. Your chats stay on your computer.

https://github.com/user-attachments/assets/a656eda9-a26e-41b3-9249-a7a4ffdd46f0

*Qwen4 35B, a 30 GB model, on a 12 GB RX 6700 XT, in Ocak's own web page.*

## Get started

**1. Install**

```bash
# Linux
curl -fsSL https://raw.githubusercontent.com/Mechres/ocak/master/install.sh | sh
```

```powershell
# Windows
irm https://raw.githubusercontent.com/Mechres/ocak/master/install.ps1 | iex
```

**2. Start it**

```bash
ocakd
```

**3. Open <http://127.0.0.1:8090>.** Ocak looks at your graphics card, RAM and free disk space, offers two or three
tested models that fit, and downloads the one you pick. If you prefer the terminal, `ocak chat` does the same there.

You need 64-bit Linux or Windows on an Intel or AMD processor, and a graphics driver with Vulkan 1.3 (current drivers
have it). Tested on AMD cards from the RX 5500 XT to the RX 9060 XT, NVIDIA (GTX 750 Ti, RTX 3080 Ti, RTX 5060) and Intel
Iris Xe. macOS and ARM are not supported.

## What you can do with it

- **Chat** in the browser or the terminal, and attach pictures, sound, PDFs and Office files.
- **Run models larger than your graphics card.** Ocak splits them between video memory and RAM by itself. With 32 GB of
  RAM, a 12 GB card runs Qwen4 35B at 70 to 100 tokens per second, with nothing to tune.
- **Use it with your tools.** It speaks the OpenAI and Anthropic APIs: `ocak connect claude` sets up Claude Code, and
  OpenCode, Pi and Open WebUI work too.
- **Talk to it.** Speech to text, text to speech, and live voice conversations with MiniCPM-o 5.5.
- **Share it at home or at work.** Up to 8 requests run at the same time, and an idle model is unloaded so the card can
  rest.

## How fast is it?

On an RX 6700 XT 12 GB, with the default settings:

| Model | Size | Reads your prompt | Writes its answer |
| :--- | ---: | ---: | ---: |
| LFM3 1.7B | 1.5 GiB | 4900 tok/s | 195 tok/s |
| Qwen3.5 4B | 2.6 GiB | 2270 tok/s | 107 tok/s |
| gpt-oss 20B | 10.8 GiB | 2210 tok/s | 127 tok/s |
| Qwen4 35B (larger than the card) | 29.8 GiB | 950 tok/s | 70-100 tok/s |
| NemoChonk 95B (larger than the card) | 26.8 GiB | 250 tok/s | 42 tok/s |

A token is a little less than a word. The default settings include drafts: Ocak guesses the next few tokens and checks
them, which is faster and gives the same answers. How much it helps depends on the text. See
[all models and how this was measured](docs/BENCHMARKS.md), the [comparison with llama.cpp](docs/COMPARISON.md), and
[results from other people's cards](https://github.com/Mechres/ocak/discussions/19).

## Using Ocak

### Get a model and chat

The web page does all of this too. In the terminal:

```bash
ocak pull unsloth/Qwen3-4B-GGUF   # download from Hugging Face into ~/models
ocak chat Qwen3-4B                # chat; /help lists the commands
```

Some models come with a drafter, a small helper for faster answers: add `--drafter` to `ocak pull` to get it too.

### Connect your tools

Start `ocakd`, then point any OpenAI-compatible app at `http://127.0.0.1:8090/v1`. For coding agents, `ocak connect`
writes the settings:

```bash
ocak connect claude --model Qwen3-4B   # Claude Code, for this folder (--global: everywhere)
ocak connect opencode                  # OpenCode
ocak connect pi                        # Pi
ocak connect claude --remove           # undo
```

It keeps everything else in the file and saves a backup first. `--dry-run` only shows the result.

### Check your PC, ask one question

```bash
ocak hw                                           # what Ocak sees
ocak assess unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M     # will it fit? Without downloading it
git log -5 | ocak run --model ~/models/Qwen3-4B-Q4_K_M.gguf --prompt-file - --prompt "What changed?"
```

All commands and options are in [docs/CONFIGURATION.md](docs/CONFIGURATION.md), the API in
[docs/SERVER.md](docs/SERVER.md).

## Supported models

Qwen, Gemma, Llama, Mistral, DeepSeek, GLM, gpt-oss, Phi, Granite and many more, Whisper for speech to text and Kokoro
for text to speech: 50 model architectures from 0.6B to 95B, and fine-tunes of them.

<details>
<summary><b>The whole list</b></summary>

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

</details>

**[All models in detail](docs/MODELS.md)**: sizes, backends, speeds and what is untested. Other
architectures can be served through a managed `llama-server` bridge.

## More ways to install

- **Update:** `ocak update` (`--check` only looks).
- **One version or another folder:** set `OCAK_VERSION` (such as `v0.23.0`) or `OCAK_INSTALL_DIR` for the installers.
- **By hand:** download the `.tar.gz` (Linux) or `.zip` (Windows) from
  [GitHub Releases](https://github.com/Mechres/ocak/releases) and unpack it. `SHA256SUMS.txt` is next to them; the
  installers check it for you.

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

### Good to know on Windows

- You need a graphics driver with Vulkan 1.3. Older cards such as the GTX 750 Ti work too, but not with Qwen4.
- Stay with the default, Vulkan. The HIP backend is experimental there.
- Live load, temperature and power are shown for NVIDIA cards, not yet for AMD and Intel.
- Settings and caches are in `%USERPROFILE%`.

## Under the hood

Ocak is written from scratch in Rust and does not build on llama.cpp.

- **Its own GPU kernels:** 130+ Vulkan compute shaders for 25 weight formats, from `F32` down to 1.58 bits, with an
  experimental HIP backend and an x86-64 CPU backend.
- **Large MoE models:** experts are split between VRAM, RAM and, where needed, the SSD, with caches in VRAM.
- **Drafts that do not change the answer:** MTP heads, DFlash and DSpark drafters, and prompt lookup.
- **Long contexts:** a paged KV cache in 8 bits or fewer, and prompts that start the same are read only once.
- **Several requests at once:** continuous batching, tool calls, JSON output, Prometheus metrics.

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) explains how it works.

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
| [docs/history/](docs/history/README.md) | Finished plans and older work logs |

## Community

- **Questions and help:** [Discussions → Q&A](https://github.com/Mechres/ocak/discussions/categories/q-a)
- **Model and feature requests:** [Model architecture & feature requests](https://github.com/Mechres/ocak/discussions/20)
- **Benchmarks on your GPU:** [Share your GPU & ocak bench results](https://github.com/Mechres/ocak/discussions/19)
- **Bugs:** [Issues](https://github.com/Mechres/ocak/issues), with your `ocak hw` and `ocak --version` output
- **Pull requests:** [CONTRIBUTING.md](CONTRIBUTING.md)
- **Security problems:** report privately, see [SECURITY.md](SECURITY.md)

## License

MIT — see [LICENSE](LICENSE). Code adapted from other projects is listed in [THIRD_PARTY.md](THIRD_PARTY.md). Release
packages list the licenses of the included Rust crates and of that code in `THIRD-PARTY-LICENSES.txt`.
