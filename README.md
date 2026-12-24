# Ocak

**Ocak** (Turkish: *hearth, forge*) is an LLM inference engine and API server written from
scratch in Rust. It runs GGUF models on the GPU through its own **Vulkan compute** kernels — no
CUDA, ROCm or llama.cpp needed to build or run — with an optional **HIP** backend and an x86-64
CPU fallback. It serves OpenAI- and Anthropic-compatible APIs, so tools like the OpenAI SDKs,
Open WebUI or Claude Code can use local models directly.

It is developed on, and tuned for, a consumer AMD desktop (Ryzen 5 5600, Radeon RX 6700 XT
12 GB, Linux / Mesa RADV), and has also been verified on AMD RDNA2/3/4 (RX 6900 XT 16 GB,
RX 7600 XT 16 GB, RX 9060 XT 16 GB), Intel Iris Xe (Linux / Mesa ANV), and NVIDIA (RTX 3080 Ti,
RTX 5060) on Linux and Windows 11. It runs models from 1.7B to 95B parameters, including
Mixture-of-Experts models larger than the card's VRAM.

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
  GPU submit per generated token.
- **Wide model support.** Llama / Qwen2, Liquid LFM2 / LFM3, Qwen3.5 / Qwen3.8 hybrids (Gated
  DeltaNet + attention), Xing4.0 29B MoE (MLA), Inkling-2-Mini 26B looped MoE, Qwen4-35B-A3B MoE
  (hyper-connections, image input), `gpt-oss` (native `MXFP4` MoE, attention sinks), `deepseek2` (MLA MoE: DeepSeek-V2/V3, GLM-4.7-Flash, Kimi-K2), image input for Qwen3-VL, Gemma 3, Gemma 4 and Muse Glimmer, audio input for Gemma 4, Qwen3-ASR speech recognition. 24 weight formats on the GPU, from `F32` down to 1.58-bit `PTQ1_0` and `MXFP4`.
- **Speculative decoding.** Native NextN MTP draft heads, DFlash / DFlash-2 block-diffusion drafters (Muse Glimmer, LFM3 1.7B), and lossless prompt-lookup (including adaptive `3–7`-token drafting on pure-attention models and lossless Mamba-2 state rollback on Nemotron-H / Cascade-3 / Bolt), all verified to be lossless (greedy output is identical with speculation on and off, and sampled DFlash-2 uses exact rejection sampling).
- **Long contexts on a 12 GB card.** Paged 8-bit, Hadamard-rotated 4-bit (`OCAK_KV_QUANT=hq4` / `hk8v4`, `-44%` / `-22%` KV VRAM with `2.5–3.0×` lower KL than plain `q4`), and ultra-compact Hadamard 4-bit K / 2-bit V (`OCAK_KV_QUANT=hk4v2`, `-56%` KV VRAM / `2.25×` smaller than `q8`, `4×` smaller than FP16) KV cache on both Vulkan and HIP, radix-tree prefix reuse, mid-generation context shifting (`OCAK_CONTEXT_SHIFT`), optional KV
  in system RAM, and MoE experts spilled to host memory with automatic VRAM budgeting. Gemma 3/4
  sliding-window layers use a small per-sequence ring instead of a full-context pool (Gemma 4 12B
  runs 31k+ tokens on 12 GB; `OCAK_SWA_POOL=0` disables it), and Qwen4-35B-A3B reaches up to
  531k tokens (Q8 KV) on 12 GB with raw indexer keys in GTT.
- **API server.** OpenAI chat / completions / embeddings / audio, Anthropic Messages (with prompt-cache usage reporting: `cache_read_input_tokens` / `cache_creation_input_tokens` and OpenAI `prompt_tokens_details.cached_tokens`), streaming, document attachments
  (PDF, Office, OpenDocument, EPUB, RTF, HTML, text), tool calling (incl. forced `tool_choice`), JSON mode, reasoning budgets, continuous batching of
  up to 8 requests, Prometheus metrics, a web dashboard and a terminal monitor.
- **Web UI.** Chat with streaming, image / audio / document attachments and a microphone, a model menu, per-model
  sampling settings, a live GPU dashboard, and a Download page for GGUF models from Hugging Face.
- **Power aware.** Unloads idle models and releases the GPU (RX 6700 XT back to ~29 W idle),
  reloading in a few hundred milliseconds on the next request.

## Supported models

| Architecture | Example models | Notes |
| :--- | :--- | :--- |
| `gemma4` | Gemma 4 E2B, E4B, 12B, 26B-A4B (MoE), 31B | local/global layers with 256/512-wide heads, shared KV layers, per-layer embeddings, logit soft-cap; image input with the model's `mmproj` (Vulkan and HIP), audio input on E2B / E4B / 12B; Vulkan, HIP and CPU |
| `gemma3` | Gemma 3 1B / 4B / 27B (12B untested) | sliding-window + global layers, GeGLU, post-norms; image input on 4B+ with the model's `mmproj` (Vulkan and HIP) |
| `qwen4exp` | Qwen4-35B-A3B (256 experts, 8 + 1 shared) | gated DeltaNet + gated attention, 4-stream hyper-connections, n-gram PLE embeddings; Vulkan (about 79-84 tok/s decode on UD-IQ4_XS, about 58 after an 11k-token prompt, up to 109 on predictable text (VRAM expert caches, GPU PLE, adaptive 1-2 draft MTP speculative decoding) and about 800-1050 tok/s prefill on a 12 GB card (0.5K-16K-token prompts), experts split between VRAM and host memory, prefix reuse between chat turns) and a CPU reference executor; sparse-attention indexer (exact for any context), `reasoning_effort` levels, image input (put the model's `mmproj-*.gguf` next to it), prefix reuse, native MTP head (`mtp-*.gguf` next to the model, on by default), concurrent requests decoded as one batch instead of queueing (4 chats at once: about 1.4x the throughput of running them one after another) |
| `nemochonk` | Mistral 5 / NemoChonk-Nano-95B-A7B-Preview (512 experts, 10 + 1 shared) | Gated Delta Product (`r=3`) + no-RoPE MQA, 3-stream hyper-connections, Latent MoE (`768`-dim) with soft-capped `ReLU²`; automatic 3-tier VRAM + GTT + parallel CPU-mmap expert placement (runs 95B `IQ2_S` at ~39 tok/s decode / ~134 tok/s prefill in `ocak bench` on 12 GB RX 6700 XT + 32 GB RAM; slower until the page cache warms up); Vulkan and CPU reference |
| `nemotron_h_moe` | NVIDIA Nemotron 3 Nano 30B-A3B (128 experts, 6 + 1 shared), Nemotron-Labs-Cascade-3-30B-A3B (same 52-layer hybrid MoE), Nemotron 3.5 Bolt 74B-A9B (latent MoE, up to 496 experts per layer, 9 + 1 shared) | hybrid Mamba2 + no-RoPE GQA + `ReLU²` MoE, one op per block, optional latent experts and NVFP4 projections with per-tensor scales; experts placed in VRAM, then host memory (GTT) with Bonus-Clock LRFU slots in VRAM, then the CPU; lossless Mamba-2 state rollback + multi-token verify unlocks prompt-lookup speculative decoding (`Cascade-3` refactor `74.2 → 85.1 tok/s`, peak `107.4 tok/s`). On 12 GB RX 6700 XT + 32 GB RAM, `ocak bench` 512 tokens: Nano Q4_K_M 664 tok/s prefill / 62-66 tok/s decode (~51 on generated text; llama.cpp `-ncmoe 13`: 288 / 25), Cascade-3 IQ4_XS 860 / 102 (~78-80 on generated text), Bolt 74B 24GB GGUF 423 / 37 (llama.cpp `-ncmoe 28`: 90 / 14); own chat template with `<think>` reasoning and XML tool calls; Vulkan and CPU reference. Dense `nemotron_h` uses the same executors but is untested |
| `dory2` | NVIDIA Nemotron-Labs-Dory 2.0 4B | looped model: 24 of its 52 layers run 4 times per token (`OCAK_DORY_LOOPS=1..4` trades quality for speed); Gated Delta Product with shared key heads, no-RoPE GQA, `ReLU²`, loop-conditioned norms and adapters; tool calls, prefix reuse between chat turns, concurrent requests decoded as one batch; Q4_K_M on a 12 GB RX 6700 XT, `ocak bench` 2048 tokens: 819 tok/s prefill / 48 tok/s decode with 4 loops, 1984 / 110 with 1; Vulkan and CPU reference. Dory 1.0 (`dory`) is a different architecture and not supported |
| `qwen3moe` | Qwen3-30B-A3B (128 experts, 8 used) | softmax router + routed experts; experts spill to host memory on small GPUs; Vulkan, HIP and CPU |
| `phi3` | Phi-3 / Phi-3.5 mini | fused QKV and gate/up, LongRoPE |
| `olmo2` | OLMo 2 0425 1B (and larger) | no pre-norms, whole-vector QK-norm; Vulkan, HIP and CPU |
| `gemma2` | Gemma 2 2B / 9B (27B not supported) | attention and final logit soft-caps, local/global alternation; Vulkan, HIP and CPU |
| `llama`, `qwen2`, `qwen3` | MiniCPM5, Llama, Qwen2, Qwen3 (0.6B-32B dense) | dense GQA, QK-norm |
| `lfm2`, `lfm3` | LFM2.5-2.6B, LFM3-1.7B | short convolutions + attention |
| `lfm2moe` | LFM2.5-8B-A1B (32 experts, 4 used), LFM2.5-24B-A2B (64 experts) | LFM2 with leading dense layers, then a sigmoid router with selection bias; tool calls in the model's own Python-style format; Vulkan, HIP and CPU |
| `spark2_5` | iFlytek Spark X2.5 / X2.6 (1.7B, 4B) | 512-token sliding-window layers + global layers with RoPE on a quarter of each head, per-head sigmoid output gate, gated GELU, native tool calling; Vulkan and CPU (HIP falls back to Vulkan) |
| `qwen35` | Qwen3.5-4B, Qwen3.8-27B, Ornith, RVN, Ternary-Bonsai | Gated DeltaNet hybrid, NextN MTP |
| `qwen35moe` | Qwen3.5-35B-A3B, Qwen3.5-122B-A10B | Gated DeltaNet hybrid, softmax MoE + sigmoid-gated shared expert; Vulkan, HIP and CPU |
| `glm4`, `glm4moe` | GLM-4-9B / 32B, GLM-4.5-Air / 4.5 / 4.6 / 4.7 | dense fused gate/up + post-norms (`glm4`), sigmoid MoE with selection bias + shared experts (`glm4moe`); Vulkan, HIP and CPU |
| `mistral3` | Ministral 3 (3B / 8B / 14B), Mistral Small 3.1 / 3.2, Devstral | dense/MoE GQA, sliding-window attention, native YaRN RoPE scaling; Vulkan, HIP and CPU |
| `minicpm5_moe` | MiniCPM5-15B-A2.5B (160 experts, 16 + 1 shared) | leading dense layer, gated GQA, sigmoid router with selection bias + shared expert, native XML tool calling; Vulkan, HIP and CPU |
| `bienenelfe1` | Bienenelfe-Mini (12B, 384 experts, 6 + 1 shared), Bienenelfe-1.1 (78B-A3.5B, untested) | 513-token sliding-window layers with RoPE + NoPE global layers, sandwich norms, QK-norm, sigmoid router with logit selection bias; Vulkan and CPU (HIP falls back to Vulkan) |
| `muse-glimmer` | Meta Muse Glimmer 1.5 30B (`meta-models/Muse-Glimmer-1.5-30B-GGUF`) | dense; 2048-token sliding-window layers with RoPE + NoPE global layers (3:1), sandwich norms, QK-norm, sigmoid output gate, normalized input embeddings, logit soft-cap; `self` / `user` / tool messages for reasoning and `<atem:...>` tool calls; image input with the model's `mmproj`; native DFlash / DFlash-2 block-diffusion speculative drafter (`dflash-*.gguf` sibling next to the model, auto-placed in GTT when VRAM is full); Vulkan and CPU. On a 12 GB card the 14.6 GiB Q4_K keeps ~12 of 52 layers in host memory (~6.4 tok/s plain, ~16.6–30.6 tok/s with lossless DFlash-2) |
| `nanbeige` | Nanbeige4.3-3B (22x2 looped layers) | looped dense GQA with inter-loop RMSNorm and per-logical-layer KV cache; Vulkan, HIP and CPU |
| `gpt-oss` | OpenAI gpt-oss-20B / 120B (32 / 128 experts, 4 active) | native `MXFP4` MoE with clamped SwiGLU, alternating SWA(128) + full attention with per-head attention sinks, YaRN RoPE, Q/K/V/O/router/expert biases, native Harmony `<|channel|>` reasoning & tool-call parsing; Vulkan (20B Q4_K_M: 1194 tok/s prefill / 112 tok/s decode), HIP (808 / 105 tok/s) and CPU |
| `deepseek2` | DeepSeek-V2 / V2-Lite / V3 / R1, GLM-4.7-Flash (30B-A3B), Kimi-K2 | Multi-head Latent Attention (MLA) with absorbed decode + generalized unabsorbed flash prefill (`192/128` and `256/256`: GLM-4.7-Flash 4K prefill 729 tok/s, `2.75×` vs absorbed), leading dense layers, softmax or sigmoid MoE with selection bias + shared expert, VRAM + GTT + Bonus-Clock LRFU expert cache (512/64: 789 tok/s prefill / 56 tok/s decode on 12 GB RX 6700 XT); Vulkan and CPU |
| `xing4_0` | Xing4.0-29B-A4B | 64-expert MoE, MLA attention, hyper-connections |
| `inkling2_loop` | Inkling-2-Mini (26.4B) | looped 128-expert MoE, NVFP4 |
| `qwen3a` + `qwen3vl` | Qwen3-ASR-1.7B | speech to text (`/v1/audio/transcriptions`) |

Other architectures can be served through a managed `llama-server` bridge.

## Performance

RX 6700 XT, Vulkan backend, `ocak bench --prompt-tokens 512 --decode-tokens 64` with the defaults
(MTP and prompt lookup on; decode measured after the 512-token prompt; full tables, HIP numbers and method in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md)):

| Model | Size | Prefill (tok/s) | Decode (tok/s) |
| :--- | ---: | ---: | ---: |
| **Qwen4-35B-A3B UD-IQ4_XS** (MoE, experts in VRAM + host, MTP) | 29.8 GiB | **784** | **79** |
| LFM3-1.7B Q6_K | 1.5 GiB | 4746 | 194 |
| MiniCPM5-2B Q4_K_M | 1.5 GiB | 3273 | 182 |
| Qwen3.5-4B Q4_K_M | 2.6 GiB | 2240 | 106 |
| Gemma 4 E4B Q4_K_M | 4.6 GiB | 1744 | 89 |
| Ornith-1.5-9B Q4_K_M (with MTP) | 5.4 GiB | 1122 | 122 |
| Qwen3.8-27B UD-IQ2_S | 7.8 GiB | 358 | 36 |
| Xing4.0-29B-A4B IQ3_M (MoE) | 12.9 GiB | 884 | 54 |
| Inkling-2-Mini Q4_K_XL (MoE) | 16.4 GiB | 477 | 44 |
| Qwen3-30B-A3B Q4_K_M (MoE) | 17.3 GiB | 427 | 84 |
| Nemotron-Labs-Cascade-3-30B-A3B IQ4_XS (MoE, VRAM+GTT) | 17.0 GiB | 860 | 102 |
| Muse-Glimmer-1.5-30B Q4_K (dense, 12/52 layers in GTT, DFlash-2) | 14.6 GiB | 250 | 31 |
| NemoChonk-Nano-95B-A7B IQ2_S (MoE, 3-tier VRAM+GTT+CPU-mmap) | 26.8 GiB | 134 | 39 |
| gpt-oss-20b Q4_K_M (MXFP4 MoE, VRAM+GTT) | 10.8 GiB | 1194 | 112 |
| GLM-4.7-Flash IQ4_XS (`deepseek2` MLA MoE, VRAM+GTT) | 15.2 GiB | 789 | 56 |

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

One-line install of the latest release (checks `SHA256SUMS.txt`; set `OCAK_VERSION=v0.16.0` to
pin a version or `OCAK_INSTALL_DIR` to choose the folder):

```bash
# Linux x86_64: installs ocak and ocakd into ~/.local/bin
curl -fsSL https://raw.githubusercontent.com/Mechres/ocak/master/install.sh | sh
```

```powershell
# Windows x86_64: installs into %LOCALAPPDATA%\Programs\Ocak and adds it to your PATH
irm https://raw.githubusercontent.com/Mechres/ocak/master/install.ps1 | iex
```

Or download the `x86_64` archive for Linux (`.tar.gz`) or Windows (`.zip`) yourself from
[GitHub Releases](https://github.com/Mechres/ocak/releases) (`SHA256SUMS.txt` is attached to each
release). Running the prebuilt binaries only requires a Vulkan 1.3 driver (or `--backend cpu`); no
Rust toolchain or shader compiler is needed.

```bash
tar -xzf ocak-*-x86_64-linux.tar.gz
./ocak hw
```

### Build from source

Requirements: Rust (stable), a Vulkan 1.3 driver, and `glslc` or `glslangValidator` (see
[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) for details and the optional HIP backend).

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
# a split GGUF, -00001-of-0000N, comes with all its parts)
ocak pull unsloth/Qwen3-4B-GGUF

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
Qwen4-35B-A3B at 1.4K tok/s prefill and 96–119 tok/s decode at 32K–60K context). Prebuilt `.zip` files are attached to GitHub Releases; to build
from source install the [Vulkan SDK](https://vulkan.lunarg.com/) (for `glslangValidator`) and
run `cargo build --release`.

```powershell
.\ocak.exe hw
.\ocakd.exe --models-dir C:\models --port 8090
```

- The Vulkan backend needs a Vulkan 1.3 GPU with `shaderFloat16`, `shaderInt8` and 8-bit storage
  support (check with `vulkaninfo`). Older cards such as NVIDIA Maxwell (GTX 750 Ti) lack fp16
  arithmetic and are rejected; use `--backend cpu` there (slow, but works for small models).
- The HIP backend (ROCm) is Linux-only; on Windows Ocak uses Vulkan, which is slower for large
  Mixture-of-Experts models such as Xing and Inkling.
- GPU telemetry read from amdgpu sysfs is Linux-only, so power and temperature readings are not
  available on Windows.
- Config and caches live under `%USERPROFILE%` (used in place of `$HOME`).
- Please report problems with your GPU/driver in a GitHub issue.

## Documentation

| Document | Contents |
| :--- | :--- |
| [docs/SERVER.md](docs/SERVER.md) | API endpoints, client compatibility, tool calling, JSON mode, security, monitoring, running as a service |
| [docs/CONFIGURATION.md](docs/CONFIGURATION.md) | `ocakd` / `ocak` options, model presets, environment variables |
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

MIT — see [LICENSE](LICENSE). Release packages list the licences of the included Rust crates in
`THIRD-PARTY-LICENSES.txt`.
