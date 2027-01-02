# Architecture

```mermaid
flowchart TD
    Clients["Clients: OpenAI / Anthropic SDKs, Claude Code, Web UI, ocak top"] --> Server["ocak-server: axum HTTP + SSE, batcher, power governor"]
    Server --> Engine["ocak-engine: model executors, sampler, MTP, prefix cache"]
    Server --> Fed["ocak-federation: llama-server bridge, fleet bridge, parity oracle"]
    Server --> Sysfs["ocak-sysfs: GPU telemetry, VRAM budget, idle sleep"]
    Engine --> Sysfs
    Engine --> Tok["ocak-tok: tokenizers, chat templates, JSON grammar"]
    Engine --> KV["ocak-kv: paged KV allocator, radix prefix tree, disk cache"]
    Engine --> VK["ocak-vk: Vulkan compute runtime + GLSL kernels"]
    Engine --> HIP["ocak-hip: optional HIP backend (hiprtc kernels, HIP graphs)"]
    Engine --> CPU["ocak-cpu: x86-64 fallback kernels"]
    Engine --> GGUF["ocak-gguf: mmap GGUF parser, dequantization, presets"]
```

## Crates

| Crate | Responsibility |
| :--- | :--- |
| `ocak-gguf` | Zero-copy `mmap` GGUF v2/v3 parsing (validated against malformed files), reference dequantization for all formats, the model catalog and `models-preset.ini`. |
| `ocak-tok` | SentencePiece and byte-level BPE tokenizers (pre-tokenizers matching llama.cpp's), chat templates (built-in plus the model's own Jinja template), the reasoning-budget governor and the JSON grammar used for JSON mode. |
| `ocak-kv` | The paged KV allocator (16-token pages), the radix tree that shares prompt prefixes between requests, and the disk-backed prefix cache. |
| `ocak-vk` | The Vulkan runtime on `ash`: device and memory management, a command recorder with push descriptors and deferred barriers, and the GLSL compute kernels compiled to SPIR-V at build time. |
| `ocak-hip` | The optional HIP backend: loads `libamdhip64` / `libhiprtc` at run time, JIT-compiles its kernels (cached on disk) and records decode steps as HIP graphs. |
| `ocak-cpu` | CPU kernels (AVX2/FMA build flags): quantized matvecs and transformer ops, used by the CPU backend, as the reference in tests, and for MoE experts offloaded to the CPU. |
| `ocak-engine` | Model loading and execution: one executor per backend and model family, the generation loop, sampling, speculative decoding and prefix reuse. |
| `ocak-server` | The HTTP API, request batching, model residency and idle sleep. |
| `ocak-federation` | The `llama-server` bridge for architectures Ocak does not implement, the fleet bridge, and the llama.cpp logit oracle used by `ocak parity-test`. |
| `ocak-sysfs` | GPU telemetry (VRAM, GTT, power, temperature, load) from `amdgpu` sysfs / hwmon or NVIDIA's NVML, and the VRAM / idle governor. |
| `ocak-cli` | The `ocakd` server binary and the `ocak` command line. |

## Executors

`NativeEngine` (in `ocak-engine`) owns one executor, chosen by architecture and backend:

| Executor | Models | Backend |
| :--- | :--- | :--- |
| `VkExec` | `llama`, `phi3`, `granite`, `granitemoe`, `olmo2`, `gemma2`, `gemma3`, `gemma4`, `diffusion-gemma`, `lfm2moe`, `spark2_5`, `qwen2`, `qwen3`, `qwen3moe`, `mellum`, `hunyuan-dense`, `hy_v3`, `smollm3`, `qwen2vl`, `qwen3vl`, `qwen35`, `qwen35moe`, `glm4`, `glm4moe`, `mistral3`, `dream`, `minicpm5_moe`, `bienenelfe1`, `muse-glimmer`, `nanbeige`, `gpt-oss`, `lfm2`, `lfm3`, `flint`, `aion`, `sensenova_loop` | Vulkan |
| `Qwen4VkExec` | `qwen4exp` | Vulkan (dense layers and routed experts on the GPU; experts split between VRAM and host-visible memory) |
| `Qwen4HipExec` | `qwen4exp` | HIP (experimental; any context length, text only, see [QWEN4-HIP.md](QWEN4-HIP.md)) |
| `Qwen4Exec` | `qwen4exp` | CPU (reference, also the fallback for layers whose experts fit nowhere) |
| `NemotronHVkExec`, `NemotronHCpuExec` | `nemotron_h_moe`, `nemotron_h`, `granitehybrid` | Vulkan (VRAM + GTT + CPU experts, Mamba-2 rollback) / CPU reference |
| `NemoChonkVkExec`, `NemoChonkCpuExec` | `nemochonk` | Vulkan (3-tier VRAM + GTT + parallel CPU-mmap experts) / CPU reference |
| `Dory2VkExec`, `Dory2CpuExec` | `dory2` | Vulkan / CPU reference |
| `ZayaVkExec`, `ZayaCpuExec` | `zaya1` | Vulkan / CPU reference |
| `DeltaMlaVkExec`, `DeltaMlaCpuExec` | `gigachat4`, `raon1`, `bailingmoe3` | Vulkan (experts in VRAM, host memory or the file) / CPU reference |
| `XingExec` | `xing4_0`, `deepseek2` | Vulkan (+ CPU for offloaded experts) |
| `InklingExec` | `inkling2_loop`, also with the packed weights of Neutrino-2 (`neutrino/`) | Vulkan (+ host memory for experts that do not fit VRAM) |
| `HipExec`, `XingHipExec`, `InklingHipExec` | dense / hybrid / MoE architectures with HIP support | HIP |
| `CpuExec` | dense and hybrid models | CPU |

The Qwen3-ASR speech model combines an audio encoder (`qwen3a`) with a `qwen3vl` text decoder run
by `VkExec`.

Beside the text executors: image encoders (`vision*.rs`; CPU, and on Vulkan where there is a `*_vk.rs`), speech input and
output (`audio/`: Whisper, Parakeet, Cohere Transcribe, Qwen3-ASR, Gemma 4's audio encoder, Kokoro, and MiniCPM-o's hearing and voice in `audio/minicpmo/`), MiniCPM-o's live
conversation (`engine/live.rs`), embedding and
reranking models of the BERT family (`text_encoder.rs`, CPU) and decision models (`decision.rs`). Sliding-window models take
their KV rings from a pool (`swa_pool.rs`, see [DESIGN-swa-kv-pool.md](DESIGN-swa-kv-pool.md)).

A decoded token is normally one GPU submission: all layers are recorded into a single command
buffer with barriers only where data dependencies require them, and greedy sampling can run on
the GPU (`argmax`) so only a token id is read back. Prefill processes the prompt in chunks of 256
or 512 tokens for dense models (up to 2048 tokens for MoE models and `gpt-oss` when free VRAM
allows, capped at 512 on integrated GPUs).

DiffusionGemma does not decode token by token. After the prompt, `engine/canvas.rs` asks the executor for passes over a
block of 256 tokens (`Executor::denoise`); each pass returns a guess, a random draw and the entropy per position, and
`Denoiser` (`canvas.rs`) decides which draws stay. A finished block is run once more as ordinary text, which writes its KV.

## Kernels

Matrix multiplications quantize activations to int8 and use integer dot-product instructions
(`dotPacked4x8`), with one scale fix-up per weight block. Decode (1 to 8 tokens, up to 16 for some formats) uses matvec
kernels; prefill uses tiled matmuls (64 rows × 128 tokens per workgroup) with split-K for
small, deep matrices. All 25 weight formats the Vulkan backend accepts have a GPU path, from `F32`
down to `Q2_0`, 1.58-bit `PTQ1_0` and native `MXFP4` and `NVFP4` (`Q4_1`, `Q8_1` and other unsupported GGML types are
rejected at load on Vulkan). Attention uses flash-attention style
kernels for prefill and split-K kernels for decode, where workgroups split the context and a
grouped-query variant reads each K/V row once for all query heads that share it.

Most kernels assume subgroups of at least 32 lanes. On drivers that could run them narrower
(Intel), pipelines are pinned to 32 lanes, except for the 16-lane builds of prompt attention and DeltaNet and the
tiled matmuls on integrated GPUs (see [CONFIGURATION.md](CONFIGURATION.md#profiling-and-debugging)); on AMD only the prefill matmuls are, because they
measured faster at wave32 while the matvecs are faster at RADV's default.

## KV cache and prefix reuse

The KV cache is divided into 16-token pages. Dense and hybrid models on Vulkan store K/V as
8-bit blocks (32 values + one scale) by default (on `<= 16 GiB` AMD APUs and discrete GPUs with up to 4 GiB, `hk8v4` by default,
auto-stepping to `hk4v2` when `< 4 GiB` of host RAM is free), which fits about 1.8× the context
of FP16; `OCAK_KV_QUANT` also supports `k8v4`, `hk8v4`, `q4`, `hq4`, and `hk4v2` (up to 4×
smaller than FP16). On UMA (or `OCAK_KV_GROW=1`), `VkExec` uses per-layer KV buffers that start
at 256 pages (4096 tokens) and grow layer-by-layer on demand. MLA (Xing) and Inkling keep FP16,
and the HIP backend uses FP16 unless `OCAK_HIP_Q8_KV=1` or `OCAK_KV_QUANT` selects a quantized
layout (`q8`, `k8v4`, `hk8v4`, `q4`, `hq4`, `hk4v2`). With `OCAK_KV_GTT=1` the cache lives in
system RAM.

A radix tree over 16-token chunks maps prompt prefixes to pages, so a new request that starts
with an already-processed prefix (the same system prompt, the previous turns of a chat) only
prefills the rest. Unused pages are evicted least-recently-used. Models with recurrent layers
(DeltaNet, short convolutions) also need the recurrent state at the resume point: during prefill the
engine snapshots it (host memory, LRU, `OCAK_REC_SNAP_MB` budget) at page-aligned positions, every
`OCAK_REC_SNAP_EVERY` tokens plus one just before the end of the prompt, and a later prompt resumes
from the longest snapshot still covered by KV pages. A resumed run finishes the prompt in a smaller batch than a full prefill would, so floating-point rounding can differ slightly and a near-tie greedy token may differ between the two. Executors with their own position-indexed KV keep
one state per request instead, for the next chat turn to resume from: Qwen4, Nemotron-H, Dory, ZAYA1, GigaChat 4, Raon-1 and Ling 3.0 take it at the start of the
prompt's final turn (`<|im_start|>`, or after GigaChat's last `<|message_sep|>`) (the next turn re-renders the generation header) once the text before it reaches
`OCAK_LINEAR_SNAP_MIN` tokens, Inkling and NemoChonk at the end of
the prompt (`[/INST]` prompts are a prefix of the next turn's). Xing's per-position KV resumes any common prefix of the
previous sequence. Inkling does the same for chats about pictures, and so does Qwen4 from any point outside a picture (a new picture costs only itself and the text around it). Qwen4 on Vulkan can keep more states of the live
sequence (`OCAK_LINEAR_SNAPS`, off by default; `linear_snaps.rs`), to resume before an old message that changed. Qwen4, Nemotron-H, NemoChonk, Dory, ZAYA1, GigaChat 4, Raon-1 and Ling 3.0 also park up to `OCAK_PARK_SEQS` earlier sequences in host memory (their whole caches and
state, with their resume points): a request that cannot continue the live sequence parks it first, and one that extends
a parked sequence copies it back, so an agent's side requests or a switch between chats do not cost a full prefill.

With `OCAK_KV_CACHE_FILE`, cached prefixes are written to disk when the model is unloaded
(8-bit compressed, tagged with the model file and KV layout) and restored on the next matching
prompt. Qwen4 on Vulkan has no such pages: it writes the longest conversation it holds as it is in memory (tokens in clear, turn-start
snapshot, KV, indexer keys, DeltaNet state; `engine/seq_file.rs`) in 64 MiB pieces with a checksum, and the first prompt
that continues it after a load resumes from there. Models with a sliding-window ring pool on Vulkan write theirs to the same
kind of file: the global pages and the ring, which come back as cached pages and a retained ring.

Prompts longer than the context are trimmed on the OpenAI routes (system message + the most
recent turns that fit, leaving room for the reply).

## Speculative decoding

Qwen3.5-family and Qwen4 models can carry a NextN "multi-token prediction" head. `MtpDrafter` runs it on
the GPU to draft 1–3 tokens ahead; the main model then verifies them in one batched pass and
keeps the longest correct prefix. The verify pass and normal decoding use bit-identical kernels,
so greedy output is exactly the same with MTP on or off (`ci/mtp_lossless.sh` checks this). For
recurrent layers, the state after each drafted token is snapshotted so rejected drafts can be
rolled back.

Models with a sibling DFlash / DFlash-2 block-diffusion drafter (`dflash-*.gguf` for Muse Glimmer 1.5 30B,
`LFM3-1.7B-DFlash2-*.gguf` for LFM3 1.7B) or a DSpark one (`<model>-DSpark*.gguf`, MiniCPM5 15B) use lossless greedy verification and exact rejection sampling at
`temperature > 0`, and dense models that spill to host memory can also use a small same-family draft model
(`OCAK_DRAFT_MODEL`). On LFM3 the verify also keeps the short-conv state after every token for the rollback, and drafts
are short (7 tokens, ended early where the drafter is unsure): its plain steps are so fast that verifying unlikely
tokens costs more than it saves.

Models without an MTP or DFlash drafter use **prompt lookup** instead: the most recent earlier occurrence of the
current n-gram in the prompt and output so far proposes following tokens (3 on recurrent/hybrid models including
Nemotron-H with Mamba-2 state rollback, adaptive 3–7 on pure-attention Vulkan models), which go through the same
verify and rollback path. It costs no extra model pass, helps most on code editing and agent work where output
repeats input, and backs off for a while after several fully rejected proposals. Qwen3.5 MoE and Qwen4 (on one Vulkan GPU)
have an MTP head and use it in copied passages only, from 8 matching tokens on; on Qwen4 steps are timed, and the more time
copies lose against the head's drafts, the longer the match has to be. JSON mode and reasoning budgets
apply to every drafted token, also to those of MTP heads; log-probabilities come from the raw logits of the verify pass. Hybrid models with ShortConv layers (LFM) draft one token
on Vulkan and do not use it on HIP, where those layers cannot roll back a multi-token verify.

## Batching

The server's batcher runs one model at a time. For dense models it keeps up to 8 requests in
flight and advances all of them with one batched forward pass per step, admitting new requests
between steps. A lone request that can use drafts runs on the single-request path until another one arrives.

Hybrid models (Qwen3.5 / 3.8, LFM) on Vulkan and HIP also batch: every sequence owns a device copy of its
recurrent state, the projections and FFN run batched across sequences, and only the recurrent
step itself (conv + DeltaNet / ShortConv, which are inherently per sequence) runs once per slot on
that slot's state. A lone request still takes the single-request path (MTP, prompt lookup, prefix
snapshots). When another request for the model arrives, the running one moves to a slot between
two tokens, so the new one does not wait for its end. If the GPU has no memory for
another sequence state, the request waits for a running one to finish. Qwen4 (`qwen4exp`, Vulkan) batches the
same way, but its KV and sparse-indexer caches are per-layer contiguous buffers rather than engine pages, so each
sequence owns a whole cache set (KV, indexer keys, DeltaNet states, PLE history, token history) that grows on its own
from 2k tokens; loading and saving a slot swaps buffer handles instead of copying. Nemotron-H, NemoChonk, Dory, ZAYA1,
GigaChat 4, Raon-1, Ling 3.0, Granite 4.0-H, Inkling-2-Mini and Neutrino-2 batch on Vulkan too (`seq_store.rs`: per-sequence buffers, also swapped by handle).
With experts in host memory Inkling steps its sequences one after another, each through the VRAM expert caches.
Xing and `deepseek2` process one request at a time.

## Memory planning for large models

At load time Ocak measures free VRAM and sizes the KV cache to fit, shrinking the context if
necessary. MoE models place as many expert layers as fit in VRAM and keep the rest in host
memory (GTT, read over PCIe) or, for Xing, compute them on the CPU. Inkling prioritizes its
looped middle layers for VRAM because they run three times per token.

When the experts of a MoE model do not fit in RAM either, `VkExec` and the executors of Nemotron-H, Xing / GLM-4.7-Flash
and Inkling read them from the model file (`expert_disk.rs`, `OCAK_EXPERT_DISK_CACHE`). Every layer keeps a cache of experts in VRAM, `DiskExpertStore` keeps recently used ones in RAM, and
the rest is read when a token needs it. The CPU has to know the routed experts first, so each such layer cuts the command
buffer in two (`Recorder::flush`). Prompt batches of 512 rows or more read whole layers, one ahead of the GPU; each batch
reads the whole file once, so the plan gives up a little expert cache for 2048-row batches. The experts a prompt used most
stay in RAM for the answer. Qwen4 and NemoChonk have a store of their own with the same switch (`disk_expert_store.rs`), which
can also read from a file with the experts alone (`ocak split-experts`).

The KV cache of a long Qwen4 conversation can leave VRAM too: a bank of pages stays there, the rest lies in host memory or, if
asked for, in temporary files on the SSD (`OCAK_RBA_KV`, `OCAK_RBA_COLD`, `rba_nvme.rs`).

With `--gpus` the layers of one model are divided over several cards (`split.rs`, see [DESIGN-multi-gpu.md](DESIGN-multi-gpu.md)).

## Power management

`ocak-sysfs` reads the GPU's counters (sysfs on AMD, NVML on NVIDIA) and Linux battery state (`/sys/class/power_supply`).
After the idle timeout (capped at 30 s on battery power) the server drops the engine, which
destroys the Vulkan device and lets the GPU clock down; the next request reloads the model from
the page cache.
