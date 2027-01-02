# Configuration

## `ocakd` options

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--host ADDR` | `127.0.0.1` | Listen address. A non-loopback address also accepts non-loopback `Host` headers. |
| `--port N` | `8090` | Listen port. |
| `--compat-port N` | — | Serve the same routes on a second port. |
| `--models-dir DIR` | `$OCAK_MODELS_DIR` or `~/models` | Where GGUF models are found (`.gguf` files, `mmproj-*` files for audio). |
| `--extra-models-dir DIR` | — | A second directory to scan. |
| `--presets FILE` | `<models-dir>/models-preset.ini` | Per-model presets (below). |
| `--sleep-idle-seconds N` | `120` | Unload an idle model and release the GPU after N seconds (`0`: use `sleep-idle-seconds` from the preset file's `[*]` section, else 120). On an AMD APU running on battery (Linux) the default becomes 30 s; a value you set is kept. |
| `--max-ctx N` | `ctx-size` from the [preset file](#context-size), else `16384` | Context window per request, for every model. Clamped per model to its training context and to the VRAM free at load time. |
| `--native-vision BOOL` | true | Serve vision models (Qwen2.5-VL, Qwen3-VL, the Qwen3.5 family, Qwen4, Gemma 3, Gemma 4, Muse Glimmer, Inkling-2-Mini, Neutrino-2, MiniCPM-o 5.5: decoder + `mmproj` in the same directory) with the native engine, with image input (and audio input on Gemma 4 E2B / E4B / 12B and MiniCPM-o 5.5, video on MiniCPM-o 5.5); `false` keeps them on the llama-server bridge. See SERVER.md. Also `OCAK_NATIVE_VISION`. |
| `--vision-max-tokens N` | 512 | Most decoder tokens one image may take (Gemma 4: at least 70; Gemma 3 and Gemma 4 12B+ at most 256). Also `OCAK_VISION_MAX_TOKENS`. |
| `--kv-pages N` | twice the context (`1× + 16` on `<= 16 GiB` APUs) | Number of 16-token KV pages (shared by the prefix cache and concurrent requests). On AMD APUs with `<= 16 GiB` of RAM, `ocakd` defaults to one context window plus 16 pages instead of two. Also `OCAK_KV_PAGES`. |
| `--gpu GPU` | the first discrete GPU | Which GPU to use: its number in `ocak hw`, or a part of its name (`RTX 5060`). Also `OCAK_GPU`. |
| `--gpus 0,1` | one GPU | Experimental, Vulkan: split one model over these GPUs (numbers from `ocak hw`, or parts of their names, or `all` for every discrete one) when it does not fit on one. Each computes a part of the layers, in this order. A model that fits on one GPU stays there, because that is faster. Not together with `--gpu`. Also `OCAK_GPUS`. See [Several GPUs](#several-gpus). |
| `--gpu-split 3,1` | by free memory and speed | Share of the layers for each GPU in `--gpus`. Uses all of them, even for a model that fits on one. Also `OCAK_GPU_SPLIT`. |
| `--draft-gpu GPU` | the model's GPU | With two or more GPUs: run the DFlash drafter on this one (Vulkan). It needs room there for the drafter and a copy of the model's token table and output matrix; what does not fit stays in host memory. Helps when the model leaves no VRAM for the drafter on its own card. For models with a [DFlash drafter](MODELS.md) only. Also `OCAK_DRAFT_GPU`, and `ocak` takes the same option. |
| `--backend vk\|hip\|cpu` | `vk` | GPU backend: Vulkan, HIP (needs the ROCm runtime at run time), or the CPU fallback. |
| `--api-key KEY` | — | Require this key on every route except the web page (`/`, `/ui`) and `/health`. Also `OCAK_API_KEY`. |

Logging uses `RUST_LOG` (e.g. `RUST_LOG=info`).

## `ocak` command line

| Command | Purpose |
| :--- | :--- |
| `ocak hw` | GPU / CPU / Vulkan / HIP telemetry and capabilities |
| `ocak hw --measure` | Adds copy rates on the selected Vulkan device: host to VRAM and back, VRAM to VRAM, the copy queue at full width and at the narrow width prefill overlap uses. Host-memory reads bound every model that does not fit in VRAM (host layers, expert-cache fills, host-resident experts), so a low host figure explains slow offloaded decode: a PCIe 4.0 x16 card reads ~28 GB/s, 3.0 x16 or 4.0 x8 ~14, a chipset or x4 slot less. Run it with the GPU otherwise idle. RX 6700 XT: 28.3 / 28.2 / 152 / 28.3 / 14.3 GB/s. |
| `ocak inspect` | List models in the models directory with architecture, size and quant types |
| `ocak chat` | Chat in the terminal; uses a running `ocakd` or starts one of its own, and offers tested models when there is none (`--model`, `--system`, `--max-ctx`, `--max-tokens`, `--temp`) |
| `ocak update` | Replace `ocak` and `ocakd` with the latest release from GitHub, after checking its checksum and that it runs here (`--check` only looks, `ocak update v0.20.0` installs that release, older ones too). Restart a running `ocakd` afterwards. Not for builds from source |
| `ocak pull SPEC` | Download a GGUF from Hugging Face: `owner/repo`, `owner/repo:Q4_K_M`, `owner/repo/file.gguf` or a URL (`--drafter` also gets the DFlash drafter, `--token` for gated repositories) |
| `ocak assess MODEL` | Will a model fit? Weights, KV cache and context from the file's header, also for one on Hugging Face (`--ctx`, `--vram`, `--backend`, `--json`) |
| `ocak shrink MODEL` | Make a 3-bit copy of a dense model that is a little too large for the GPU (`--out`, `--force`) |
| `ocak connect TOOL` | Point Claude Code, OpenCode or Pi (`claude`, `opencode`, `pi`) at `ocakd`; `openai` prints the address and variables for any other client (`--dry-run`, `--remove`, `--global`) |
| `ocak run --model M --prompt P` | Answer one prompt without a server (`--prompt-file FILE`, `-` for stdin, `--no-think`, `--raw`, `--max-tokens`, `--max-ctx`, `--backend`, and for sampling `--temp`, `--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`, `--seed`) |
| `ocak bench` | Prefill / decode throughput of every local model as a Markdown table (`--filter`, `--prompt-tokens`, `--decode-tokens`, `--backend`) |
| `ocak count-test` | Long-context correctness check: continue "Counting: 1, 2, …, N," on every native model |
| `ocak parity-test` | Compare logits against the CPU path and llama.cpp (needs the parity oracle, see [DEVELOPMENT.md](DEVELOPMENT.md)) |
| `ocak kv-probe`, `ocak depth-probe` | Write logits or top predictions at several depths of a long text, to compare KV cache layouts, builds or engines (`scripts/depth_compare.py`) |
| `ocak tokenize` | Token ids of a text |
| `ocak mtp-test` | Check that a model's MTP draft head agrees with the main model |
| `ocak asr FILE` | Write down the speech in an audio file with Whisper, Parakeet, Cohere Transcribe or Qwen3-ASR: `--model` (default: Qwen3-ASR in the models directory), `--language tr` (Whisper, Cohere Transcribe), `--timestamps` (all but Qwen3-ASR), `--backend cpu` |
| `ocak tts TEXT` | Speak a text with Kokoro into a WAV or MP3 file: `--file` instead of TEXT, `--voice bm_george`, `--voices` (list them), `--speed 1.2`, `-o speech.wav`, `--model` (default: the first Kokoro in the models directory), `--phonemes` (the text already is phonemes) |
| `ocak top` | Live terminal dashboard of a running `ocakd` (`--addr`, `--api-key`) |

`ocak run` puts the prompt in the model's chat format, as `ocakd` does. The answer goes to stdout; the model's reasoning
and the speeds go to stderr. `--prompt-file` and `--prompt` together send the file followed by the prompt, and piped input
is read when neither is given. Without `--max-tokens` it runs until the model is done, and without `--max-ctx` the context
is 8192 tokens or what a longer prompt needs.

`--raw` sends the text as is (the only mode before v0.17.0), for base models, benchmarks and scripts that apply a chat
format themselves; it stops after 64 tokens and has a 2048-token context unless told otherwise. Many chat models answer
raw text with nothing at all.

## Model presets

`models-preset.ini` (llama.cpp's router preset format) holds per-model defaults. `[*]` applies to
every model; a section named after a model (its file name without `.gguf`) overrides it.

```ini
version = 1

[*]
sleep-idle-seconds = 120

[Qwen3.5-4B-Q4_K_M]
temp = 0.6
top-p = 0.95
top-k = 20
```

### Aliases

`alias` (or `a`) sets model name aliases, comma-separated (to be used by API), as in llama.cpp:

```ini
[MiniCPM5-15B-A2.5B-Q4_K_M]
; model name aliases, comma-separated
alias = minicpm, minicpm-15b
```

Case matters. Replies still carry the model's own id, and `/v1/models` lists the names in `aliases`. Deleting a model
takes its id only. The file is read when the server starts.

When an alias is already the id or an alias of another model, that model keeps the name and the log has a warning. An
alias in `[*]` goes to every model without its own, so it only works with one such model.

### Context size

`ctx-size` (or `c`) sets the context window of a model, as in llama.cpp:

```ini
[*]
c = 16384

[Qwen3.5-4B-Q4_K_M]
ctx-size = 65536   ; 0: the context the model was trained with
```

`--max-ctx` on the command line overrides the file for every model the native engine runs. The value is clamped like
`--max-ctx`: to the training context and to the VRAM free at load time. An invalid value is ignored with a warning.

### Draft models per model

For dense models that spill to host memory, a small same-family model can speed up decoding
(speculative decoding; output is unchanged, see `OCAK_DRAFT_MODEL` below for when it pays off).
Set it per model in the preset file instead of for the whole server:

```ini
[gemma-3-27b-it-Q4_K_M]
draft-model = gemma-3-1b-it-Q4_K_M   ; a catalog model id, or a path to a .gguf
draft-tokens = 5                      ; tokens drafted per verify step (default 5)
```

`draft-model` overrides `OCAK_DRAFT_MODEL` for that model; `none` (or `off`) disables the draft for it,
including in `[*]` for every model that has no entry of its own. A draft that cannot be found, is
the model itself, or has an incompatible vocabulary is ignored with a log message. The draft's size
is counted when the server plans VRAM, and it loads before the target so it gets its VRAM first.

Keys Ocak's native engine uses for sampling defaults (requests override them): `temp`, `top-p`,
`top-k`, `min-p`, `repeat-penalty`, `presence-penalty`, `frequency-penalty`. Built-in defaults:
temperature 0.7, top-p 0.95, top-k 40, the rest off. Models served through the llama.cpp bridge
additionally get `ctx-size` (or `c`), `cache-type-k`, `cache-type-v`, `fa`, `n-gpu-layers`, `n-cpu-moe` and `ub`
passed to `llama-server`.

## Several GPUs

For a model that is too large for one GPU (experimental, Vulkan):

```sh
ocakd --gpus 0,1            # or --gpus all
ocakd --gpus 0,1 --gpu-split 3,1
```

Each GPU computes a part of the layers, one after the other, and hands its result over through system RAM. This makes room,
not speed: weights that would otherwise be read from system RAM are in VRAM. While a reply is written, one GPU works and
the others wait; on prompts longer than a batch (256 to 2048 tokens) all of them work at once. A
model that fits on one GPU stays there, and a listed GPU that is not needed is left out. The division is printed when a
model is loaded. `--gpu-split` sets it by hand and uses every GPU with a share above 0.

Drafts work as on one GPU: prompt lookup, MTP heads, DFlash drafters and draft models. Only Qwen4 does not draft copied passages with prompt lookup next to its MTP head there. MTP heads and DFlash drafters run on
the last GPU of the split, a DFlash drafter on another one with `--draft-gpu`; a draft model goes to the GPU where it is
fastest, before the layers are divided. Diffusion models that draft for themselves (Nemotron-Labs-Diffusion) do not do so on
a split.

Several chats at once share every step, as on one GPU, and pictures and audio work too; their encoder runs on the first GPU
of the list.

These models stay on the first GPU of the list: Gemma 4 E2B / E4B, looped models, diffusion models, and all with an
executor of their own but Qwen4 (Nemotron-H, NemoChonk, ZAYA1, Xing, GLM-4.7-Flash, Inkling, GigaChat 4, Ling, Dory).
For Qwen4, each GPU keeps as many experts of its own layers in VRAM as fit; `OCAK_QWEN4_VRAM_EXPERTS_MB` counts per GPU. `ocak assess` and the file list of the Web UI's Hugging Face page estimate for all GPUs of `--gpus` together; without `--gpus` they say when a second discrete GPU would help. The recommended models on the first start count one GPU only.

It has been checked with several parts on one GPU, where the results are bit-identical to the whole model, and it ran on a
Windows laptop with an RTX 4060 and an AMD integrated GPU. There, on battery power, a 14B model was slower split (8 tok/s)
than on the RTX 4060 with the CPU's help (12 tok/s), so compare with `--gpu` alone. Reports are welcome, with `ocak hw`,
the lines printed at load, and `OCAK_SPLIT_TIMING=1`, which prints how long each GPU takes for a step.

## Environment variables

Most people need none of them: the defaults are measured. Each can also be set for the service that runs `ocakd`.
Measurements behind the longer entries are in [PERFORMANCE.md](PERFORMANCE.md#measurements-behind-the-settings).

### Common

| Variable | Meaning |
| :--- | :--- |
| `OCAK_MODELS_DIR` | Models directory (default `~/models`). |
| `OCAK_API_KEY` | API key (same as `--api-key`). |
| `OCAK_GPU` | Which GPU to use (same as `--gpu`, for `ocak` and `ocakd`). |
| `OCAK_GPUS`, `OCAK_GPU_SPLIT` | GPUs to split one model over, and the share of each (same as `--gpus` and `--gpu-split`). |
| `OCAK_DRAFT_GPU` | GPU for the DFlash drafter (same as `--draft-gpu`). |
| `OCAK_ALLOW_REMOTE_HOST=1` | Accept non-loopback `Host` headers while bound to loopback (e.g. behind a reverse proxy). |
| `OCAK_SEED=N` | Fixed sampling seed (default: random per request). |
| `HF_TOKEN` | Hugging Face token for the Download page (gated or private repositories); `HUGGING_FACE_HUB_TOKEN` or `~/.cache/huggingface/token` work too. |
| `LLAMA_CPP_DIR` | llama.cpp checkout used for the `llama-server` bridge and, at build time, the parity oracle (default `~/llama.cpp`). |
| `MERGEN_SERVER_URL` | Fleet server for `fleet:` models (default `127.0.0.1:8088`). |

### Memory and context

| Variable | Meaning |
| :--- | :--- |
| `OCAK_KV_QUANT=q8\|k8v4\|hk8v4\|q4\|hq4\|hk4v2` | Format of the KV cache: fewer bits give a longer context in the same VRAM. Default `q8` (`hk8v4` on AMD APUs with up to 16 GiB of RAM and discrete GPUs with up to 4 GiB of VRAM). See [KV cache formats](#kv-cache-formats). |
| `OCAK_KV_CACHE_FILE=PATH` | Keep the evaluated conversation in this file when a model is unloaded or `ocakd` closes, and go on from it after a restart. `{model}` in the path gives each model a file of its own. Not encrypted. See [Conversations on disk](#conversations-on-disk). |
| `OCAK_KV_PAGES` | KV page count (same as `--kv-pages`). |
| `OCAK_KV_GROW=0\|1` | Per-layer growable KV pool in `VkExec` (default on for UMA / integrated GPUs, off on discrete GPUs). Starts non-SWA KV pools at 256 pages (4096 tokens) and doubles layer-by-layer on demand so short chats do not reserve gigabytes upfront. `1` forces on, `0` disables. |
| `OCAK_KV_GTT=1` | Keep the KV cache of dense / hybrid models in system RAM (host-visible GPU memory) instead of VRAM: context is then limited by RAM, at some decode speed cost. Not used by the models with their own executor (Qwen4, Nemotron-H, NemoChonk, Xing, Inkling). |
| `OCAK_CONTEXT_SHIFT=0` | Disables mid-generation sliding-window context shifting (default `1` on pure-attention text generations). When enabled, hitting `max_ctx` during a long reply drops the oldest ~25% of middle tokens (keeping the system prompt head and most recent ~75%) and continues generating instead of stopping with `finish_reason=length`. |
| `OCAK_VRAM_RESERVE_MB=N` | VRAM (MiB) the Vulkan weight placement keeps free for the KV cache, activations and driver overhead on a discrete GPU (default: the KV pool size plus 512). Layers of a dense / hybrid model that do not fit under that line stay in host memory (`ocak: weights exceed free VRAM: layers N.. stay in host memory`), which is much slower. Lower it to keep more layers on the GPU, raise it if a load fails with an out-of-memory error. Measured on a 12 GB RX 6700 XT with the desktop idle: a 10.1 GiB model with 2048 context used about 0.55 GiB beyond its weights. |
| `OCAK_GTT_RESERVE_MB` | MoE models on Vulkan with a discrete card: system RAM usable by the GPU that expert weights leave free (default `1536` MiB, NemoChonk `768`). The driver needs it when another program takes VRAM; without it the GPU is lost with "Not enough memory for command submission". After such a loss `ocakd` leaves 1 GiB more free on the next load (at most 4). |
| `OCAK_GPU_KIND=apu\|discrete` | Overrides the APU / discrete decision used for memory budgeting (amdgpu sysfs has no integrated-GPU flag, so by default a GPU with <= 2 GiB of VRAM and a larger GTT counts as an APU, whose budget is VRAM + GTT clamped by free host RAM). Set `discrete` for a small discrete card taken for an APU, or `apu` to force the unified accounting. |
| `OCAK_CPU_FFN` | Auto by default. A dense model larger than free VRAM (Vulkan, discrete GPU): the CPU computes a part of every layer's FFN from system RAM while the GPU does the rest, instead of the GPU reading whole layers over PCIe. At load Ocak times the CPU and the bus (about 0.1 s) and splits accordingly, or not at all when the CPU is too slow to help. `0` never, `1` whenever the model allows it. Prompts and batches (drafts, several chats at once) are computed by the GPU alone. |
| `OCAK_N_CPU_MOE=N` | MoE models on Vulkan / HIP (Xing, Inkling, Qwen3 MoE, Gemma 4 MoE): number of layers whose experts stay in host memory. By default as few as the free VRAM allows, and more of them (at most three quarters) when a long `--max-ctx` needs the room. A set `N` is never changed; one that leaves no layer in VRAM can lose the device. |
| `OCAK_EXPERT_CACHE=N` | MoE models whose experts do not all fit in VRAM: how many experts each layer in host memory keeps in a VRAM cache (out of 128; at most 48, `0` off). More make answers faster and prompts slower, as fewer whole layers stay in VRAM. Default 32 for Qwen3 and Gemma 4 MoE, 24 for Inkling, 16 for Xing, 48 for MiniCPM5 MoE, 40 to 64 for models with 256 experts. The output stays the same. Qwen4 sizes its cache by itself (up to 128 per layer); there only `0` is of use. |
| `OCAK_EMBD_VRAM=1` | HIP and Vulkan: keep a large untied `token_embd.weight` and Gemma 4's `per_layer_token_embd.weight` in VRAM. By default they live in host-visible memory (they are only gathered, one row per token): frees 400-550 MiB on 9B-27B Qwen models and ~1.8 GiB on Gemma 4 E2B / E4B, at the same speed. The VRAM that frees goes to resident layers when a dense model spills (Qwen3.8-27B Q2_K: 52 -> 55 of 64 layers in VRAM, decode +17%). |
| `OCAK_MOE_STAGE_MIN=N` | Vulkan, MoE models with experts in host memory: prompts (or last chunks) of at least N tokens copy each such layer to VRAM first, shorter ones read the experts in place. Same output. Default on discrete AMD cards 96 to 400, by model; other cards always copy (`0`). Worth trying `160` on NVIDIA and Intel Arc: prompts of 40 to 150 tokens got up to twice as fast on an RX 6700 XT. |
| `OCAK_COLD_READ=0\|direct` | Linux and Windows: weights that are not in memory yet are read with four parallel reads, past the page cache when the file is larger than 60% of the free RAM. `0`: page faults on the mapped file instead. `direct` (Windows): always past the cache. |

#### KV cache formats

| `OCAK_KV_QUANT` | Bits for keys / values | Memory against `q8` | Quality |
| :--- | :--- | ---: | :--- |
| `q8` | 8 / 8 | | the reference |
| `k8v4` | 8 / 4 | -22% | nearly the same everywhere (KL 0.04 at most) |
| `hk8v4` | 8 / 4, values rotated | -22% | as `k8v4`, smaller error |
| `q4` | 4 / 4 | -44% | small loss on most models, a large one on some small ones (Qwen3-1.7B) |
| `hq4` | 4 / 4, rotated | -44% | 2.5 to 3 times less error than `q4`; still visible on Qwen3-1.7B |
| `hk4v2` | 4 / 2, rotated | -56% | the smallest |

When unsure take `hk8v4`, and prefer `hq4` to `q4`. The speed is the same. The loss depends on the model, not on the length of
the context. This works on the generic Vulkan executor (dense, hybrid, Gemma), Qwen4 and the MTP drafter; the CPU and the
models with latent attention (Xing, Inkling) ignore it. On HIP, whose default is 16 bits, any of the values turns the quantized cache on.

#### Conversations on disk

With `OCAK_KV_CACHE_FILE` a conversation goes on after a restart without reading it again.

- **When it is written**: when the model is unloaded or `ocakd` closes (Ctrl+C, SIGTERM, a closed console window, log-off or shutdown of
  Windows). Running replies then end at their next token. Windows allows about 5 s for this except after Ctrl+C; if that is not enough, the
  file stays as it was. A killed process, such as the server that `ocak chat` starts, saves nothing.
- **What is kept** (Vulkan): dense models keep their cached prefixes. Qwen4 and sliding-window models (Muse Glimmer, Gemma 3/4, gpt-oss and
  others) keep one conversation, the longest. On Qwen4 that is one of at least `OCAK_PARK_MIN` tokens, and one under 4096 never replaces a longer one.
  A sliding-window model only goes on near the end of the conversation (Muse Glimmer: the last 500 tokens or so). Hybrid models other than Qwen4,
  conversations with pictures and models split over several GPUs are not kept.
- **Several models**: one file holds one model, and the next one replaces it. With `{model}` in the path, such as `~/ocak-kv/{model}.kv`, each
  gets a file of its own, named after the model file and eight hex digits of its path.
- **Size**: at 128K tokens with `k8v4` about 2 GB for Qwen4 35B-A3B and 0.8 GB for Muse Glimmer 30B. Ocak never deletes such a file by itself.
- **Privacy**: the file is **not encrypted**. Anyone with the model can turn it back into text, and the path of the model file is readable in it.
- While it is set, `OCAK_QWEN4_IDLE_SHRINK_MS` has no effect: a grown context keeps its VRAM until the model is unloaded.
  A conversation longer than the context is not read, and its file stays.

### Drafts (speculative decoding)

| Variable | Meaning |
| :--- | :--- |
| `OCAK_DISABLE_MTP=1` | Turn speculative decoding off. |
| `OCAK_MTP_DRAFTS=1..4` | Draft tokens per speculative step (default 2; up to 4 for Qwen4 on Vulkan and HIP). Copied passages that prompt lookup drafts next to an MTP head take 3. |
| `OCAK_MTP_FROM=PATH` | Borrow the NextN MTP head from another GGUF of the same model when the loaded file has none (e.g. a Qwen3.8 IQ2_S quant). |
| `OCAK_MTP_MIN_PROB=P` | GigaChat 4 and Qwen3.5 MoE (Ornith 35B): only verify drafts that the draft head gives at least this probability, all of a step together (default 0.8 and 0.6). |
| `OCAK_MTP_EMA_THRESH=X` | How often drafts have to be right for more than one per step (default 0.65 on Qwen4, 0.5 elsewhere). |
| `OCAK_MTP_LMHEAD_AUTO` | Models with an MTP head on Vulkan (Qwen4, Ornith, RVN, Bonsai and others), on by default: the draft head looks only at the part of the vocabulary before the Chinese tokens (or at the first `OCAK_MTP_LMHEAD_K`), at the Chinese ones while the reply is in Chinese, and at everything when many words of the reply lie outside, as in Japanese or Russian. Same text, 2-9% faster on a 12 GB card. `0`: always everything; see [DESIGN-mtp-lmhead-auto.md](DESIGN-mtp-lmhead-auto.md) for the finer settings. |
| `OCAK_MTP_LMHEAD_K=N` | Models with an MTP head on Vulkan: the draft head only looks at the first N tokens of the vocabulary (for example 98304). Rarer tokens are not drafted, the text stays the same. |
| `OCAK_PROMPT_LOOKUP=0` | Turn off drafts copied from earlier text, which models without another drafter use by default (Qwen3.5 MoE and Qwen4 next to their MTP head). They help most where the reply repeats the input, as in code editing; the text stays the same, and they pause while they are not accepted or not faster. |
| `OCAK_DFLASH=0` | Do not use DFlash, DFlash-2 and DSpark drafters or Neutrino-2's draft head. They are used (Vulkan) when a matching file lies next to the model, or beside it in a folder with `dflash` in its name: `dflash-<model>*.gguf`, `<model>-DFlash2-*.gguf`, `<model>-DSpark*.gguf`, `neutrino-2-draft.gguf`; the smallest if there are several. `ocak pull <model> --drafter` gets them. Steps are timed, and drafts are made only while that is faster. They work for a lone request; the text stays the same. |
| `OCAK_DFLASH_MODEL` | Explicit path to a DFlash / DFlash-2 `.gguf` drafter file (overrides sibling auto-discovery). |
| `OCAK_DFLASH_GTT` | Set to `1` to keep all DFlash weights in host memory. By default each weight goes to VRAM as long as 512 MiB stay free, and the rest to host memory. |
| `OCAK_DSPARK_CONF_THRESH` | With a DSpark drafter: end a draft where its confidence head falls below this value (0 to 1, default `0`: never). |
| `OCAK_NEUTRINO_DRAFTS=N` | Most tokens that Neutrino-2's draft head proposes per step (1-7, default 3). Those it is not sure enough of are not checked. 4 helps with reasoning, 3 with everything else. |
| `OCAK_DRAFT_MODEL=PATH` | A small GGUF of the same family that drafts for a dense model (`gemma-3-1b-it` for `gemma-3-27b-it`). The text stays the same. Worth it for models that do not fit in VRAM (Gemma 3 27B on a 12 GB card: 2.9 to 4.5 tok/s), not for those that fit, nor for MoE models. Per model: [`draft-model`](#draft-models-per-model). |
| `OCAK_DRAFT_TOKENS=N` | Tokens drafted per step with a draft model (1-12, default 5). |

### Conversations and concurrent requests

| Variable | Meaning |
| :--- | :--- |
| `OCAK_HYBRID_SOLO=0\|1` | A lone request runs on a path of its own, where all drafts work, and moves to a batched slot between two tokens when another request arrives. `1` or `always`: never move, others wait (best speed for the first request). `0`: always use slots. Xing and GLM-4.7-Flash have no slots: their requests run one after the other. |
| `OCAK_PARK_SEQS=N` | Models with an executor of their own (Qwen4, Nemotron-H, NemoChonk, Dory, ZAYA1, GigaChat 4, Raon-1, Ling 3.0; Vulkan): conversations kept in RAM while another one runs (default 4, `0` off). Coming back to one costs a copy instead of reading its prompt again, which helps agents with side requests. About 90 MiB at 1.1K tokens and 200 MiB at 7.8K. The least recently used go first. |
| `OCAK_PARK_MIN=N` | Shortest sequence worth parking (default 256 tokens, Nemotron 1024). |
| `OCAK_PARK_RESERVE_MB=N` | RAM that parked conversations leave free (default 2048). With less available, nothing new is parked and each request first drops parked ones, least recently used first. On Windows the model file's cached pages are released first (they stay cached): Windows does not count them as available otherwise. |
| `OCAK_NO_LINEAR_SNAP` | Qwen4, Nemotron-H, Dory, ZAYA1, GigaChat 4, Raon-1 and Ling 3.0: do not snapshot the linear state before the final assistant turn (disables prefix reuse between chat turns). |
| `OCAK_LINEAR_SNAP_MIN=N` | Qwen4, Nemotron-H, Dory, ZAYA1, GigaChat 4, Raon-1 and Ling 3.0: shortest prefix (tokens before the final turn) that gets that snapshot (default 256). Taking it splits the prefill, an extra pass over the weights (~0.15-0.2 s on a 12 GB card with host-resident experts) that only a later, longer turn pays back. |
| `OCAK_LINEAR_SNAPS=N` | Qwen4 on Vulkan: states of a conversation kept in RAM (default 1). With more, a prompt that changes an old message (an edit, an agent that clears old tool results) is read again from the last state before the change instead of from its start. Each takes about 66 MB, and parked conversations keep theirs too: with 6, up to 1.7 GB. None is taken when less than `OCAK_PARK_RESERVE_MB` of RAM would stay free, nor for chats with images; a model split over several GPUs keeps fewer. |
| `OCAK_REC_SNAP_MB=N` | Host-memory budget for recurrent-state snapshots used for prefix reuse on hybrid models (default 1536, `0` disables). A 27B DeltaNet model needs ~150 MiB per snapshot. |
| `OCAK_REC_SNAP_MIN=N` | Shortest prompt (tokens) that gets recurrent-state snapshots (default 1024). Capturing one splits the prefill, which costs an extra pass over the weights (~0.2-0.4 s on a 27B), more than a short prompt is worth. |
| `OCAK_REC_SNAP_EVERY=N` | Tokens between periodic recurrent-state snapshots during prefill (default 2048, rounded to 16). |
| `OCAK_SLOTS_MTP=0` | No drafts while several chats share a step. By default dense hybrid models with an MTP head (Qwen3.5 27B, RVN, Bonsai) draft one token per chat on Vulkan, for up to three chats, while that is faster: two chats together get 20-45% more. On Qwen4 only a single text chat in a slot drafts; `0` also saves its buffers. |
| `OCAK_SLOTS_MTP_WARM=0` | Skip prompt-tail warm-up for slot drafting (at most 256 evaluated rows). Does not disable drafting. Parked snapshots do not retain drafter buffers. |
| `OCAK_SWA_POOL=0` | Vulkan and HIP: turn off the KV ring pool of sliding-window models (Gemma 3/4, Muse Glimmer, gpt-oss and others; those layers then use the full paged pool). On by default; see `docs/DESIGN-swa-kv-pool.md`. |
| `OCAK_SWA_LEASES=N` | Number of SWA ring leases, i.e. concurrent sequences plus retained continuations (default 5, down to 2 when free VRAM is short, so that the rings do not cost context or push layers to host memory; further concurrent requests wait for a ring). On Vulkan, with a long answer, one of them may hold a copy of the end of its prompt, for "Regenerate". On disk, models using the pool keep one conversation (`OCAK_KV_CACHE_FILE`, Vulkan). |
| `OCAK_BATCH_PREFILL_CHUNK=N` | Most prompt tokens a new request evaluates between two tokens of the running ones (default: the model's own chunk). Smaller chunks keep running replies smoother and read prompts slower. |

### Pictures, sound and video

| Variable | Meaning |
| :--- | :--- |
| `OCAK_MUSE_VISION_HOST=0\|1` | Where the encoders of Muse Glimmer, Inkling-2-Mini / Neutrino-2, MiniCPM-o 5.5 and the speech recognition models keep their weights: `1` host memory, `0` VRAM. By default VRAM when 1 GiB stays free, else host memory, which costs up to 0.4 s per picture. |
| `OCAK_VISION_CPU` | Force the CPU vision encoder (diagnostic: much slower than the Vulkan one, which matches it to within about 2%). |
| `OCAK_VOICE_FAST=1` | Spoken replies of MiniCPM-o 5.5: the `fast` voice for requests that name neither `normal` nor `fast` (the web page names one, see its settings). It has 8-bit matrices in the voice, 1.6 to 2 times as fast and a little less exact. With `tts/MiniCPM-o-5_5-tts-Q8_0.gguf` next to the F16 file (`llama-quantize` makes it) that is used too. Default off. |
| `OCAK_FFMPEG` | The `ffmpeg` program that reads video files sent to MiniCPM-o 5.5 (default: the one in the `PATH`). |

### Experts on the SSD

MoE models that are too large for VRAM and RAM together can read experts from the model file while they run: recently used ones
stay in VRAM and RAM. The model file is never written. The text is the same as from RAM, but slower. For Vulkan and one GPU.

| Model | Without `OCAK_EXPERT_DISK_CACHE` |
| :--- | :--- |
| Qwen4, NemoChonk | Off. With `auto`, only where layers would otherwise run on the CPU; on APUs only NemoChonk |
| gpt-oss, Qwen3 / Qwen3.5 MoE, MiniCPM5, Gemma 4 MoE and others of the generic executor | On when the experts are larger than all of the RAM |
| GLM-4.7-Flash, Xing, Inkling 2 | The same. Not for Neutrino-2 |
| Nemotron-H, Granite 4 hybrids | The same. Experts that do not fit otherwise run on the CPU, which answers faster while most of them fit in RAM; the SSD reads long prompts faster |

What to expect with 12 GB of VRAM and an SSD of 2.8 GB/s: gpt-oss-120b (59 GiB) with 32 GB of RAM answers at 4-6 tok/s once warm. A memory limit of
Docker or systemd is respected.

| Variable | Meaning |
| :--- | :--- |
| `OCAK_EXPERT_DISK_CACHE=0\|auto\|1` | Read experts from the SSD while the model runs: `0` never, `auto` when they do not fit in memory, `1` always. What happens without it depends on the model, see above. |
| `OCAK_EXPERT_RAM_MB=auto\|N` | RAM in MiB for recently used experts. `auto` (default) grows from `OCAK_EXPERT_RAM_MIN_MB` (256) to `OCAK_EXPERT_RAM_MAX_MB` (3072; without it, models other than Qwen4 and NemoChonk may use all free RAM) while `OCAK_EXPERT_RAM_RESERVE_MB` (3072) stays free, and shrinks when RAM gets short. `N` is a fixed limit, `0` none. |
| `OCAK_EXPERT_VRAM_RESERVE_MB=N` | Free VRAM in MiB to keep (default 384). When other programs take it, the expert cache shrinks, and it grows again later. `OCAK_EXPERT_VRAM_ADAPT=0`: fixed size. |
| `OCAK_EXPERT_SIDECAR=auto\|1\|0\|build\|rebuild` | Use a second file, `<model>.ocak-exp`, in which each expert can be read in one piece. `auto` (default) uses it if it is there, `build` and `rebuild` make it, `0` ignores it. See [Experts in a file of their own](#experts-in-a-file-of-their-own). `OCAK_EXPERT_SIDECAR_PREFILL=1`: also read prompts in half layers when the full GGUF is kept. |
| `OCAK_EXPERT_DIRECT_IO=auto\|0\|1` | Single experts are read past the page cache of the system (`1`) or through it (`0`). `auto` (default): through it when the free RAM can hold all of them. |
| `OCAK_EXPERT_PREFILL_DIRECT_IO=auto\|0\|1` | The same for the large reads of prompts of 64 tokens and more. |
| `OCAK_EXPERT_PREFILL_ASYNC=0\|1` | Prompts: read the next layer while the GPU computes the current one (default `1`). `OCAK_EXPERT_PREFILL_RESERVE_MB=N`: RAM that the 1 to 3 buffers for it leave free (default 512, on Windows 1024). |
| `OCAK_EXPERT_L3_THREADS=N` | Most threads that read experts from the file at once (1-16, default 6). |
| `OCAK_DEFER_L2_ADMIT=0\|1` | NemoChonk: copy experts read from the SSD into the RAM pool while the GPU works, instead of before (default `1`). Same output. |
| `OCAK_EXPERT_LOOKAHEAD=auto\|1\|0` | NemoChonk: guess the experts of the next layer and read them while the GPU finishes the current one. Same output. `auto` (default) stops where the guesses are poor. Finer settings: `OCAK_EXPERT_LOOKAHEAD_K` (1), `OCAK_EXPERT_LOOKAHEAD_ACROSS_NONE` (1). |
| `OCAK_EXPERT_L3_PRUNE_THRESH=F` | NemoChonk, **changes the replies**: leave out experts that would have to come from the SSD and whose share of the weight is below `F` (default `0`, off). `0.06` to `0.07` made answers 29-63% faster on an 8 GB RX 6700S without errors in a small test; at `0.09` they got worse. The same prompt can give another text each time. Limits: `OCAK_EXPERT_L3_PRUNE_MAX_DROP` (4), `OCAK_EXPERT_L3_PRUNE_MIN_KEEP` (5); `OCAK_EXPERT_L3_PRUNE_RENORM=0` does not rescale the others. |

#### Experts in a file of their own

`OCAK_EXPERT_SIDECAR=build` writes `<model>.ocak-exp` next to the GGUF, which takes as much space again as the experts (Qwen4 UD-IQ3_XXS: 13.2 GiB)
and made its answers about 43% faster on an RX 6900 XT with little VRAM for experts.

Without more disk space, for NemoChonk and gpt-oss on Vulkan:

```bash
ocak split-experts --model model.gguf                                     # model-backbone.gguf and the .ocak-exp file
ocak split-experts --model model.gguf --delete-source                     # also removes the original, after comparing every byte
ocak split-experts --restore --model model-backbone.gguf --out model.gguf # the whole GGUF again
```

Other programs cannot open the backbone. With prompt chunks above 1024 tokens rounding can change a word.

### Long contexts of Qwen4 outside VRAM

For Qwen4 on Vulkan. The names stand for Residency-Biased Attention, the method behind it.

| Variable | Meaning |
| :--- | :--- |
| `OCAK_RBA_KV=auto\|1\|0` | Keep a fixed bank of KV pages in VRAM and the rest in host memory, so that a long context does not take VRAM from the expert cache. Same output. `auto` (default): on discrete GPUs with up to 8 GiB of VRAM, once the context is longer than the bank. `1`: always. `0`: never. On larger cards it makes long prompts slower (RX 6700 XT 12 GB, 69K tokens: 1300 to 1010 tok/s). |
| `OCAK_RBA_COLD=auto\|gtt\|nvme` | Where the other pages are. `auto` (default) never writes to disk; `gtt`: host memory. `nvme`: a limited pool in RAM and temporary files on the SSD, for contexts of 256K to 1M tokens on GPUs with up to 8 GiB and on APUs; not used while several requests run at once. |
| `OCAK_RBA_RAM_MB=auto\|N` | With `nvme`: size of the pool in RAM in MiB. `auto` (default) grows from `OCAK_RBA_RAM_MIN_MB` (128) to `OCAK_RBA_RAM_MAX_MB` (512) while enough RAM is free, and shrinks when it is not. `0`: no pool. |
| `OCAK_RBA_RAM_RESERVE_MB=N` | With `nvme`: RAM in MiB that the pool leaves free (default: `OCAK_EXPERT_RAM_RESERVE_MB`, else 3072, or 2048 on an APU; at most half of the RAM). |
| `OCAK_RBA_NVME_DIR=PATH` | With `nvme`: folder for the temporary files (default `$XDG_CACHE_HOME/ocak/kv`, on Windows `%LOCALAPPDATA%\ocak\kv`). They disappear when Ocak ends. |
| `OCAK_RBA_DIRECT_IO=auto\|0\|1` | With `nvme`: read and write the files past the page cache of the system (default on, `0` off). |
| `OCAK_RBA_PAGES=N` | Pages of 16 tokens per attention layer in the bank (544-2048, default 1088: 17,408 tokens). |
| `OCAK_RBA_PREFILL_SLICE=N` | Tokens of a prompt that are looked up in the bank at a time (default 64; `0`: prompts do not use the bank, with `gtt`). |
| `OCAK_RBA_PROF=1` | Print hit rates and the amount copied every 32 tokens and at exit. |

### Qwen4

| Variable | Meaning |
| :--- | :--- |
| `OCAK_QWEN4_VRAM_EXPERTS_MB` | Qwen4 on Vulkan and HIP: routed-expert bytes kept in VRAM (auto-sized from the free VRAM: amdgpu's sysfs on an AMD GPU, else the driver's `VK_EXT_memory_budget`, both less a 512 MiB margin, else the `DEVICE_LOCAL` heap less 768 MiB + 256 MiB; fallback 6500); the rest go to host-visible memory (`OCAK_QWEN4_GTT_EXPERTS_MB`: amdgpu's free GTT minus `OCAK_GTT_RESERVE_MB`; else 14500 MiB capped by the available RAM), and layers that fit in neither run their experts on the CPU. |
| `OCAK_QWEN4_PB=N` | Qwen4 on Vulkan: prefill chunk in tokens (256-3072; default 2048 with 14 GiB of VRAM or more, else 1024). Larger ones read long prompts faster and leave less VRAM for cached experts, which makes answers slower. |
| `OCAK_QWEN4_PB_LEND=N` | Qwen4 on Vulkan: a long prompt borrows VRAM from the expert caches for chunks of this size (default `3072`, `0` off) and gives it back at the first token of the answer. Prompts of 12K to 20K tokens are read 13-16% faster; those under about 3K do not change. Only for a lone request. |
| `OCAK_QWEN4_MTP=0` | Qwen4 on Vulkan: do not draft with the MTP head. It is used when it is in the model file, next to it as `mtp-` plus the model's file name (of a split model: its first part), or named by `OCAK_MTP_FROM`, which wins. It takes about 0.7 GiB of VRAM and makes answers 12-20% faster, up to 55% on predictable text. `OCAK_QWEN4_MTP_CACHE`: experts of the head kept in VRAM (default 48). |
| `OCAK_QWEN4_GROW` | `qwen4exp` on Vulkan: `0` allocates the KV/indexer caches for the whole `--max-ctx` at load (the old behaviour); by default they start at 16k tokens and grow on demand, so a large `--max-ctx` costs nothing for short chats (docs/DESIGN-kv-grow.md). Default `1`. |
| `OCAK_QWEN4_CAP0` | First KV capacity in tokens when growing (tests use a small value to force tier crossings). Default `16384`. |
| `OCAK_QWEN4_SHRINK` | `qwen4exp` on Vulkan: `0` keeps the grown KV capacity after a long request instead of shrinking back when the next request reuses nothing cached. Default `1`. |
| `OCAK_QWEN4_IDLE_SHRINK_MS=N` | Qwen4 on Vulkan: how long after a long request the grown KV caches shrink back while nothing runs (default 30000); `0` keeps them until the next request. |
| `OCAK_QWEN4_SLOT_CAP0` | `qwen4exp` on Vulkan: first KV capacity in tokens of each concurrent request's own cache set (it grows in doublings as that request needs; the request running when slots start keeps the solo caches). Default `2048`. |
| `OCAK_QWEN4_SLOT_GTT` | `qwen4exp` on Vulkan: `1` puts every concurrent request's cache set in host-visible GTT (normally only when VRAM is full; tests the fallback). |
| `OCAK_QWEN4_SLOT_PREFIX=1` | Qwen4 on Vulkan: opt into slot-path prefix reuse. A finished slot's evaluated token history and sequence state share the host/GTT LRU (`OCAK_PARK_SEQS`) with solo entries. A later slot must extend that entire evaluated history by at least one token. A shared system prompt alone is not enough. A hit consumes the entry; in-flight slots do not share live state. Off by default: a finished slot is then kept for the next turn on either path, see `OCAK_PARK_SEQS`. |
| `OCAK_QWEN4_MIN_SLOTS` | Qwen4 on Vulkan: the smallest per-layer VRAM expert cache the planner will build (default 12; below it the host-resident layers run uncached). With 9 layers resident on a 12 GB card, decode was 34.5 tok/s with no cache, 36.2 with 8 slots, 46.9 with 13 and 53.9 with 31. It used to be 24, which removed the cache for any `--max-ctx` above about 20k. |
| `OCAK_QWEN4_NO_STAGE` | Qwen4 on Vulkan: prefill reads host-resident experts in place instead of copying each layer into VRAM staging buffers first. Default on for an APU / integrated GPU (there VRAM and host memory are the same RAM, so the copy is RAM to RAM) and off on discrete cards, where reading over PCIe is slower (RX 6700 XT, 787-token prompt: 378 vs 520 tok/s). `1` forces it, `0` keeps the copies. Output is bit-identical either way. |
| `OCAK_QWEN4_STAGE_OVERLAP` | Qwen4 on Vulkan: prefill copies the next host-resident layer's experts into a second VRAM staging set on the copy queue while the current layer computes (default on when the GPU has a second compute queue family and some experts live in host memory; about +30-38% prefill on a 12 GB card, bit-identical output; costs one layer of experts, ~416 MiB on UD-IQ4_XS, from the expert cache). `0` copies each layer just before use, as before. |
| `OCAK_QWEN4_RAW_GTT` | `qwen4exp` on Vulkan: unpooled raw indexer keys (`ix.raw`) use a fixed-size circular ring buffer (~10–15 MiB total instead of 5 GiB at 1M context) kept in VRAM by default; `OCAK_QWEN4_RAW_GTT=1` places the small ring in host-visible GTT instead. |
| `OCAK_QWEN4_IDX_F16` | `qwen4exp` on Vulkan: opt-in packed FP16 storage (`packHalf2x16`) for pooled indexer keys (`ix.pooled`), halving pooled indexer VRAM (1.25 GiB → 640 MiB at 1M) and doubling `idx_score` bandwidth (`0` by default for 100% bit-exact FP32 top-512 selection; `1` enables FP16). |
| `OCAK_QWEN4_PREFILL_SPLIT` | Qwen4 on Vulkan: prefill chunks submit their command buffer every this many layers (default 8) instead of once per chunk. A whole chunk in one submission can run past the kernel's GPU hang timeout (amdgpu: 2 s by default) on long prompts and mid-range cards; the split costs no measurable prefill speed. |
| `OCAK_QWEN4_SPLIT` | Qwen4 on Vulkan: decode-sized steps (1-4 tokens) submit the command buffer after this many layers (default 10; `0` = one submit at the end) and keep recording the rest, so the GPU starts while the CPU is still recording (about +4% decode). Their small inputs are recorded into the command buffer instead of separate upload submits. |
| `OCAK_QWEN4_DEFER` | Qwen4 on Vulkan: `0` puts a barrier after every dispatch instead of only where the recording needs one (the default lets independent work in a phase overlap: about +4-6% decode). For debugging suspected races. |
| `OCAK_QMVQR5=0\|1` | Vulkan on AMD (RADV): kernels that read 2 rows at a time instead of 4, for steps of 2 to 5 tokens (drafts, several chats) with Q4_K, Q5_K, Q6_K and Q8_0 weights. The text is the same. By default discrete RDNA2 cards use them for the matrix sizes where they are faster; `1` uses them for all sizes and on every AMD GPU (not measured on RDNA3 and later), `0` never. |
| `OCAK_MOE_DEDUP=1` | Qwen4 on Vulkan: experts that several tokens of a draft step share are read once. Same text; about the same speed on an RX 6700 XT. |

These change the replies, or may change their wording:

| Variable | Meaning |
| :--- | :--- |
| `OCAK_CACHE_ROUTE_BIAS=X` | Qwen4 on Vulkan, experimental: adds `X` to the router logit of experts that are already in the VRAM cache when the experts of a token are chosen (try `0.3`), so fewer are copied over PCIe. Off by default: it changes the replies, which then also depend on what the cache holds. |
| `OCAK_MISS_SKIP_THRESH=X` | Qwen4 on Vulkan, experimental: leaves out experts of the lower half of a token's choice that are not in the VRAM cache and weigh less than `X` (try `0.05`). Off by default: it changes the replies. |
| `OCAK_EXPERT_K_ACTIVE=N` | Qwen4 on Vulkan, experimental: runs only the `N` most likely of a token's 8 experts in layers with a VRAM expert cache (try `4`) while writing; the others keep their share of the weights (arXiv:2609.04575). On an RX 6700 XT `4` is about 10% faster. Off by default: it changes the replies more than `OCAK_CACHE_ROUTE_BIAS` does. |
| `OCAK_EXPERT_K_ACTIVE_MIN_LAYER=L` | With `OCAK_EXPERT_K_ACTIVE`: layers before `L` keep all experts (default 0; try `6`). |
| `OCAK_EXPERT_PRUNE_MODELS=A,B` | Limits `OCAK_EXPERT_K_ACTIVE`, `OCAK_CACHE_ROUTE_BIAS` and `OCAK_MISS_SKIP_THRESH` to Qwen4 models whose name or file name contains one of these texts (case does not matter), for a server with several models. Without it they apply to all. |
| `OCAK_MTP_EXPERT_K_ACTIVE=N`, `OCAK_MTP_CACHE_ROUTE_BIAS=X` | Qwen4 on Vulkan: only N experts per token in the draft head, and a preference for those already in VRAM. Drafts can get worse, the text stays the same. Off by default. |
| `OCAK_VK_DOWN_SUM=1`, `OCAK_BF16_V2=1` | Qwen4 on Vulkan: one kernel for the experts' last matrix (Q4_K) and their sum, and a faster one for BF16 matrices. They round differently, so the wording of a reply can change. |
| `OCAK_Q8_INT8_ALL=1` | Vulkan: Q8_0 weights from 1M values use the int8 decode kernels too. Rounds differently, so the text can change. |

For diagnosis:

| Variable | Meaning |
| :--- | :--- |
| `OCAK_QWEN4_PROF` | Qwen4 on Vulkan: print per-phase wall times per decoded token (CPU embed, upload, record, GPU + readback), dispatches/barriers per token and the expert-cache hit rate every 32 steps (`OCAK_GPU_PROFILE=1` adds per-kernel GPU times). `OCAK_QWEN4_TRACE=file` writes the routed expert ids per layer. |
| `OCAK_QWEN4_LAYERS` | Qwen4 (CPU and Vulkan): run only the first N layers (diagnostic, to compare hidden states with `OCAK_QWEN4_TOP=1`). |
| `OCAK_QWEN4_NOBATCH` | Qwen4 on Vulkan: prefill one token at a time (diagnostic; the batched path is about 10x faster and agrees to within kernel noise). `OCAK_QWEN4_TOP=1` prints the top-6 log-probabilities after each prefill. |
| `OCAK_QWEN4_DENSE` | Qwen4 on Vulkan: force dense attention even past ~2050 tokens (diagnostic; the model was trained with the sparse indexer, so this is less faithful). |

### NemoChonk, Nemotron-H and Xing

| Variable | Meaning |
| :--- | :--- |
| `OCAK_NEMOCHONK_PB` | NemoChonk on Vulkan: prefill chunk in tokens (32-1024, default 1024; up to 4096 in disk mode, where the default depends on free VRAM). Each chunk re-reads the GTT-resident experts over PCIe and streams the CPU-tier ones through VRAM, so larger chunks prefill faster (IQ2_S, 1024-token prompt: 256 -> 117, 1024 -> 169 tok/s); smaller ones need less VRAM for scratch buffers. |
| `OCAK_NEMOCHONK_MTP=1\|auto` | NemoChonk on Vulkan: draft with a separate MTP file (`mtp-*nemochonk*.gguf` next to the model, or `OCAK_MTP_MODEL`). Off by default: on a 12 GB RX 6700 XT replies got 26-42% slower. `auto`: only when most experts are in memory. `OCAK_MTP_DRAFTS` sets the drafts (1-4), `OCAK_MTP_L2_MB` (128) and `OCAK_MTP_DIRECT_IO` how the drafter reads its experts. |
| `OCAK_NEMOCHONK_STREAM` | NemoChonk on Vulkan, when some MoE layers run from the CPU: `0` turns off the prefill stream buffer. Otherwise leftover VRAM (after the resident layers, up to the largest CPU-layer expert tensor) holds it, and a prefill chunk of 64+ tokens copies those layers' expert tensors through it, a range of experts at a time, and runs them as a grouped matmul on the GPU (CPU-layer time per 256-token chunk ~280 -> ~130 ms on IQ2_S). The GTT-layer expert cache gets what VRAM is left after it. |
| `OCAK_NEMOCHONK_STREAM_MB` | Caps the NemoChonk prefill stream buffer (MiB); a tensor larger than the buffer is streamed in several expert ranges. |
| `OCAK_NEMOCHONK_GTT_STAGE` | NemoChonk on Vulkan: `0` disables staging GTT-resident MoE layers through the VRAM stream buffer during prefill (from 256 tokens on a discrete AMD card, see `OCAK_MOE_STAGE_MIN`, else from 64); on by default (+7% 1K-token prefill). |
| `OCAK_NEMOCHONK_WARM_CPU` | NemoChonk on Vulkan (Unix): `0` stops the CPU layers' experts from being read into memory in the background after loading (on by default; without it the first ~100 tokens of an answer wait for the disk). |
| `OCAK_NEMOCHONK_DENSE=1` | NemoChonk on Vulkan: attend every position even past 2,048 tokens (diagnostic). By default each token then attends the 2,048 positions that the model's indexer picks, as the model was trained; that takes 2 KB of VRAM per token of context for the keys and up to 16 MB for the scores (more above 512K tokens of context). GPUs without 16-bit float shaders always attend every position, and the log says so. |
| `OCAK_NEMOCHONK_PROF` | NemoChonk on Vulkan: print the per-token decode split every 32 tokens (GPU work + readback before the CPU-expert layers, CPU/DiskCached expert time with L1/L2/L3 hit rates, L2/L3 micro-breakdown, and lookahead precision, final GPU wait, total). The load line shows the expert placement (VRAM / GTT / DiskCached / CPU-mmap layers and cache slots). |
| `OCAK_NEMOTRON_PB=N` | Nemotron-H and Granite 4 hybrids on Vulkan: prefill chunk in tokens (16-2048, default 1024, 2048 when experts are read from disk). |
| `OCAK_NEMOTRON_CACHE_SLOTS=N` | The same models: cached experts to aim for, per layer in host memory or on disk (default 24). More of them speed up decoding and leave fewer whole layers in VRAM. |
| `OCAK_NEMOTRON_PREFILL_SPLIT=N`, `OCAK_NEMOTRON_SPLIT=N` | The same models: layers per submission in prefill (default 8), and the layer after which a decode step submits its first part (default 6). |
| `OCAK_XING_MLA_UNABS=0` | Xing on Vulkan: keep the attention of prompts absorbed. By default chunks of 256 tokens and more unpack the latent cache, which reads long prompts up to 1.9x faster, for about 85 MiB of VRAM and slightly different rounding. Needs `VK_VALVE_shader_mixed_float_dot_product`. |

### Dory, ZAYA1, GigaChat 4, Raon-1, Ling 3.0, Nemotron-Labs-Diffusion

| Variable | Meaning |
| :--- | :--- |
| `OCAK_DORY_LOOPS=N` | Dory 2.0: how often the looped layers run per token (1 to 4, default from the file: 4). Fewer loops are faster and less accurate: 110 / 77 / 59 / 48 tok/s with 1 / 2 / 3 / 4 on an RX 6700 XT. Read when the model loads. |
| `OCAK_DORY_KV` | Dory 2.0: `per_loop` (default from the file) keeps a KV cache for every loop, `last_loop` one that each loop overwrites: less than half the KV memory with 4 loops, slightly different results. |
| `OCAK_DORY_PB=N` | Dory 2.0 on Vulkan: prefill chunk in tokens (16-2048, default 512). |
| `OCAK_ZAYA_PB=N` | ZAYA1 on Vulkan: prefill chunk in tokens (32-2048, default 1024). |
| `OCAK_SELF_DRAFT` | Nemotron-Labs-Diffusion on Vulkan: `0` turns off drafting with its masked-diffusion mode, `always` drafts even while plain steps are faster. |
| `OCAK_SELF_DRAFTS=N` | Drafts per step (1-14) for it. By default the number follows how many were accepted lately. |
| `OCAK_SELF_DRAFT_LORA=DIR` | Folder with `adapter_model.safetensors` and `adapter_config.json`, NVIDIA's adapter for the drafting pass. Default: `linear_spec_lora` beside the model, if there. `0`: do not use it. |
| `OCAK_ZAYA_DRAFT` | ZAYA1.5-8B-Diffusion: `1` lets the model draft for itself with its diffusion heads, from the GGUF or from `draft-heads.safetensors` beside it (`OCAK_ZAYA_HEADS=PATH` for another place; 0.7 GiB of VRAM). Steps are timed, and it goes back to plain decoding while that is faster; `always` drafts regardless. Off by default. |
| `OCAK_ZAYA_CANVAS=N`, `OCAK_ZAYA_DRAFTS=N` | Mask tokens per drafting pass (1-16, default 12) and tokens drafted from them (1-7, default 5). The model was trained with 16 and 7; on an RX 6700 XT that is 10% slower. |
| `OCAK_DELTA_MLA_PB=N` | GigaChat 4, Raon-1 and Ling 3.0 on Vulkan: prefill chunk in tokens (16-2048, default 1024). Smaller chunks leave more VRAM for experts and read prompts more slowly. |
| `OCAK_DELTA_MLA_CACHE_SLOTS=N` | GigaChat 4, Raon-1 and Ling 3.0 on Vulkan: cached experts per host-resident layer to aim for (default 48, Raon-1 24; at most 128); whole layers move to host memory to make room. More of them make decoding faster and prompts slower. |
| `OCAK_DORY_SPLIT=N`, `OCAK_ZAYA_SPLIT=N`, `OCAK_DELTA_MLA_SPLIT=N` | The layer after which a decode step submits its first part, as `OCAK_VK_SPLIT` (default 12, 8 and 4). |

### Performance tuning (Vulkan)

Defaults are tuned on an RX 6700 XT; these exist mainly for experiments
([PERFORMANCE.md](PERFORMANCE.md) explains each choice).

| Variable | Default | Meaning |
| :--- | :--- | :--- |
| `OCAK_PREFILL_CHUNK` | 256-2048 | Tokens per prefill chunk; can only be lowered. MoE models (Qwen3 MoE, MiniCPM5 MoE, Bienenelfe, gpt-oss) use the largest of 2048 / 1024 / 512 / 256 that fits the free VRAM, at most 512 on integrated GPUs and with a sliding window above 512 tokens (Gemma 4 MoE). Dense models: 512 up to half the VRAM, else 256. |
| `OCAK_PREFILL_Q256=1` | off | Coarser int8 activation scales in prefill (one per 256 values): a few % faster, slightly less accurate. |
| `OCAK_PREFILL_CONE=0` | on | Models with the sliding-window ring whose last layers are all sliding-window ones (Gemma 3 1B, 4B and 27B): run those layers for the whole prompt. By default, prompt batches stop before them when nothing reads their keys later; the output is the same (measured on 4B). |
| `OCAK_MMQ=0\|1` | on (off on AMD APUs without int8 dot product, i.e. Vega) | Disable (`0`) or force (`1`) the int8 prefill matmuls. Vega APUs lack hardware `sdot4` and default to the packed fp16 tiles while keeping int8 decode (`OCAK_QMV_INT8`). |
| `OCAK_QMV_INT8=0` | on | Disable the int8 decode matvecs (K-quants, IQ formats, NVFP4, PTQ1_0, Q8_0, Q5_0, Q4_0). |
| `OCAK_QMMT_MIN` | 9 (Intel Arc: 64) | Smallest batch that uses tiled matmuls. |
| `OCAK_QMV_ROWS` | AMD with Mesa (Linux) and an int8 dot product: 1 | Matvecs for 2 to 16 tokens at once (checking drafts, concurrent chats) take 4 rows per subgroup. `0`: one row, and tiled matmuls from `OCAK_QMMT_MIN` tokens on. |
| `OCAK_QMM_COOPMAT` | `0` | Experimental, RDNA4 with Mesa RADV and NVIDIA (ignored elsewhere): int8 prefill matmuls, dense and MoE, on the GPU's matrix units with `1`, for batches over 128 tokens. On an RX 9060 XT prompts of 200 to 8192 tokens are read 11-45% faster. Not measured on NVIDIA yet: the log says which matrix size is used, or which ones the driver offers instead. |
| `OCAK_ATTN_COOPMAT` | `0` | Experimental, needs `OCAK_QMM_COOPMAT=1`: prompt attention on the GPU's matrix units too with `1`, for head size 128 with the 8-bit KV cache and no sliding window. |
| `OCAK_QMM_TN16` | auto (RDNA3+) | Dense int8 prefill GEMM tile width for non-`HAS_MIN` formats: `1` uses wider `TN=16` (`BN=256`, faster on AMD RDNA3/4) for batches over 128 tokens, `0` keeps `TN=8` (`BN=128`, avoids VGPR spills on RDNA2). |
| `OCAK_QMM_ACC` | off | `auto`: on AMD RDNA GPUs before RDNA3 with an int8 dot product, except with Mesa's RADV (not measured), each dense int8 prefill matmul (128-token tiles) runs the build that suits its format and size: the original, or one that sums its dot products with the accumulating instruction, which takes fewer instructions and registers with AMD's Windows driver. Same bits. Formats that were not timed keep the original, as does every matmul with any other value or on other GPUs. |
| `OCAK_QMM_SPLITK` | 160 | Split-K workgroup target for small-`m` tiled int8 matmuls. |
| `OCAK_IDX_SLICE` | 128 | Qwen4 `idx_score` scratch slice size in token rows (clamped `16..=16384`), bounding long-context score scratch to ~17 MiB at 128k. |
| `OCAK_DELTANET_CHUNK=1` | off | Enable chunkwise-parallel DeltaNet (`deltanet_chunk_128`) for large prefill batches (`batch >= 256`, `head_dim == 128`, no snapshots; off by default: prompts of 16K and 64K tokens are read 14-15% slower on an RX 9060 XT with Qwen4 35B-A3B). |
| `OCAK_SWIGLU_FUSE=0` | on | Disable fused `swiglu` + Q8 quantization (`quant_swiglu_q8`) on grouped MoE down projections. |
| `OCAK_LIVE_STATS=0` | on | Silence live `[speed]` prefill and rolling 32-token decode/draft lines on stderr. |
| `OCAK_ATTN_SPLIT_MIN` | 32 | Context length from which decode attention is split across workgroups. |
| `OCAK_ATTN_SPLIT_CHUNK` | 64 | Minimum tokens per split (per-head kernel). |
| `OCAK_ATTN_GQA=0` | on | Disable the grouped-query split attention kernel (head_dim up to 512; Gemma 4 global layers use a 4-head, 512-wide build). |
| `OCAK_ATTN_PREFILL_512=0` | on | Vulkan: disable the flash prefill attention kernel for head_dim 257-512 (Gemma 4 global layers; falls back to the single-pass wide kernel). |
| `OCAK_ATTN_PAIR_MIN` | 2048 | Vulkan: context length from which draft tokens are checked two per attention pass, reading the KV cache half as often (head_dim up to 128, up to 256 on RDNA3 and later or when this is set; no sliding window; short drafts on models with few KV heads stay one by one). `0`: at any length; a number above the context length: never. |
| `OCAK_ATTN_GQA_HPW=8` | 4 | Query heads per workgroup in the grouped kernel. |
| `OCAK_ATTN_GQA_CHUNK` | 32 | Minimum tokens per split (grouped kernel; grows with context). |
| `OCAK_NO_FDOT2=1` | off | Do not use `VK_VALVE_shader_mixed_float_dot_product` in attention. |
| `OCAK_ATTN_QREG=0\|light\|full` | by driver | Prompt attention that keeps the queries in registers (head sizes 256 and 512, MLA models; `full` also 128). `light` needs fewer registers (default on NVIDIA, Intel and AMD's own drivers, such as Windows), `full` is the build for AMD with Mesa, `0` goes back to the shared-memory builds. With `VK_VALVE_shader_mixed_float_dot_product` only `0` makes a difference. |
| `OCAK_ATTN_ROWS=0\|1` | `1` on AMD with Mesa | Attention without shared memory, for head sizes 64, 128, 256 and 512. `0` goes back to the builds of `OCAK_ATTN_QREG` (setting that one does the same); `1` tries it with other drivers that allow 32-lane subgroups. With AMD's own Windows driver an RX 6900 XT was 4-7% faster on prompts and 3-10% on answers with one model of head size 128; elsewhere the gain was small. Untested on NVIDIA and Intel. The text can differ. |
| `OCAK_VK_SHARED_MAX=<bytes>` | device limit | Treat the device as having at most this much compute shared memory, to run the smaller prefill attention builds other GPUs get (49152: NVIDIA). |
| `OCAK_VK_AHEAD=0` | on | Do not record the next decode step while the GPU runs the current one (generic executor; 1-4% slower, same text). |
| `OCAK_VK_SPLIT=N` | 4 | The layer after which a decode step submits its first part, so that the GPU starts while the CPU still records (4-9% faster; `0`: one submission at the end). Qwen4 has `OCAK_QWEN4_SPLIT`. |

### HIP backend

HIP is experimental. Up to v0.23.0 it can give wrong replies or none at all on RDNA1 cards (RX 5500 to 5700, issue #172): use Vulkan there, or set
`OCAK_HIP_SMALL_BATCH=4096`, which later versions do by themselves. MoE models still use the suspect kind of kernel for their experts.
More switches for Qwen4 on HIP are listed in [QWEN4-HIP.md](QWEN4-HIP.md#settings).

| Variable | Meaning |
| :--- | :--- |
| `OCAK_HIP_Q8_KV=1` | Quantized KV cache on HIP (8-bit; ~1.8× the context of its FP16 default) for dense / hybrid models whose head size is a multiple of 32. `OCAK_KV_QUANT=k8v4`, `hk8v4`, `q4`, `hq4`, or `hk4v2` on HIP also selects the quantized cache in that layout (about 2.3× / 3.2× / 4.0× the FP16 context; `hq4`, `hk8v4`, and `hk4v2` apply full-head Walsh-Hadamard rotation); `OCAK_KV_QUANT=q8` is the same as `OCAK_HIP_Q8_KV=1`. |
| `OCAK_HIP_FAST_MATH=1` | Compile the matmul kernels with `-ffast-math` (a few % faster; disables MTP, which would no longer be lossless). |
| `OCAK_HIP_CACHE_DISABLE=1` | Bypass the compiled-kernel cache in `$XDG_CACHE_HOME/ocak/hip`. |
| `OCAK_HIP_SMALL_BATCH=N` | Prefill chunks of 9..N tokens run their matmuls as groups of 8-row matvecs instead of a 128-token tile (default 31, on RDNA1 all of them; `0` disables). 11-token prompts prefill 2.2x faster, 15-token ones on a 27B IQ model 3.1x. |
| `HIP_AUDIT=1` | HIP: print a telemetry summary at exit (kernel launches per kernel, H2D/D2H traffic, stream syncs and their wait time, compiled modules, unique dispatch fallbacks, and the tensor-placement inventory of the model). Off by default; unlike `OCAK_HIP_PROFILE` it does not synchronize after launches. |
| `OCAK_QWEN4_HIP_EXPERTS=0` | Qwen4 on HIP: keep every routed-expert layer on the CPU mmap instead of placing them in VRAM / pinned GTT. |
| `OCAK_QWEN4_RES_DEV=0` | Qwen4 on HIP: disable the VRAM-resident residual pipeline (default on) and run the host-residual path instead (A/B measurements, or debugging). The device path keeps the 4-stream residual, hyper-connections, GDN state and the attention KV cache in VRAM, with one host sync per layer. |
| `OCAK_QWEN4_HIP_GRAPH=0` | Qwen4 on HIP: disable hipGraph replay of layers 2..40 + head mixer (default on, one capture then one launch per token; positions come from a device buffer). |
| `OCAK_QWEN4_GPU_HEAD=0` | Qwen4 on HIP: keep the 398 MiB `output.weight` on the CPU. By default it goes to VRAM on 10 GiB+ GPUs and the lm_head (and MTP draft head) run as GPU matvecs with a 1 MB logits download; measured +2.9 tok/s on a 12 GB RX 6700 XT. |
| `OCAK_HIP_INK_PB=N` | Inkling on HIP: prefill chunk in tokens (default 512; 256 is the fallback when the scratch does not fit). Each chunk re-stages every host-resident expert layer over PCIe, so 512 prefills about 40% faster than 256 on a 3k-token prompt; 1024 was slower again on a 12 GB card. `OCAK_HIP_INK_ATTN_OLD=1` goes back to the previous attention kernels. |
| `OCAK_HIP_TRACE_LAYERS=1` | Debug: no decode graph capture, per-layer hidden-state checksums. |
| `OCAK_HIP_CHECK=1` | Debug: when a prompt's logits come back as NaN or all zero, read the buffers on the GPU again and print where the bad values start (readback, output head or the first bad layer). Good results cost no extra GPU work, so the timing of the run does not change. |
| `OCAK_HIP_DIR=PATH` | Folder with the HIP runtime libraries, searched before `HIP_PATH`, `ROCM_PATH` and `ROCM_HOME`. |
| `OCAK_HIP_PROFILE=1` | Print the time per kernel at exit; every launch is waited for, so the run is slower. |
| `OCAK_PLE_PREFETCH=0` | `qwen4exp` on HIP: do not read the n-gram table rows of the later prompt chunks ahead on a background thread. |
| `OCAK_HIP_CACHE_FILL_CHUNKS=N` | `qwen4exp` on HIP: GPU workgroups per expert copied into the VRAM cache (`1`-`256`, default `4`). |

### CPU backend

| Variable | Meaning |
| :--- | :--- |
| `OCAK_CPU_KV_F32=1` | CPU backend: keep the KV cache as 32-bit floats instead of 16-bit ones (the default with F16C, half the memory). |
| `OCAK_CPU_SPIN=1` | CPU backend: worker threads spin between the short parallel steps instead of sleeping. 4-10% faster decode on an idle laptop, nothing on a desktop, and up to half the speed when other programs are busy. Off by default. |
| `OCAK_CPU_Q8=0`, `OCAK_CPU_NO_BATCH=1` | CPU backend: the 32-bit float kernels instead of the integer ones; prompts token by token. Both are much slower. |

### Profiling and debugging

| Variable | Meaning |
| :--- | :--- |
| `OCAK_VK_QMM_ANY_WIDTH` | Vulkan, Intel: `1` lets the driver pick the subgroup width of the tiled matmuls and uses them from 9 tokens up; `0` pins them to 32 lanes, where they run out of registers (integrated GPUs then skip them). Default `1` on integrated GPUs (Iris Xe: 976-token prompt 34 -> 95 tok/s, issue #9), `0` on Arc cards, which nobody has measured yet. No effect on the width on AMD and NVIDIA. |
| `OCAK_VK_DELTANET_SG16=0\|1` | Vulkan, Intel: the DeltaNet kernels (Qwen3.5 / 3.6 / 4) in 16-lane builds. Default `1` on integrated GPUs (375 instead of 1775 ms for a 976-token prompt on an Iris Xe, issue #9), `0` on Arc cards, which nobody has measured yet. Same output. |
| `OCAK_VK_ATTN_SG16=0\|1\|2` | Vulkan, Intel: prompt attention in 16-lane builds (`1`), also with packed fp16 for head sizes 256 and 512 (`2`). Default `2` on integrated GPUs (Iris Xe: 101 to 163 tok/s, issue #9), `0` on Arc cards, which nobody has measured yet. To try them on AMD, add `OCAK_ATTN_QREG=light OCAK_NO_FDOT2=1`. |
| `OCAK_VK_COPY_QUEUE=0` | Vulkan: do not open the second (async compute) queue used for bulk copies alongside the main queue (`OCAK_QWEN4_STAGE_OVERLAP`). Only opened on discrete GPUs (an integrated GPU would copy RAM to RAM). With it, every buffer is shared by both queue families. |
| `OCAK_COPYQ_GROUPS` | Vulkan copy queue: workgroups of the strided copy shader (default `3`, about 14 GB/s on an RX 6700 XT; `0` uses the driver's copy). At full PCIe speed (8+ workgroups or the driver copy, ~28 GB/s) the host reads slow the main queue's kernels about as much as the overlap saves. |
| `OCAK_GPU_PROFILE=1` | After `ocak run` / `ocak bench`, print GPU time per kernel (dispatches are serialized while profiling). `=grid` splits it per dispatch shape. |
| `OCAK_VK_PROF_RECORD=1` | Vulkan decode: every 64 tokens print the CPU time spent recording the command buffer versus submit + GPU + read-back, per token (with the split on, the first part is already running while recording continues). |
| `OCAK_MTP_PROFILE=1` | Print speculative decoding statistics and timings. |
| `OCAK_MTP_NOFILL=1` | Experiment: skip refilling the draft head's KV for accepted tokens. |
| `OCAK_VK_VALIDATION=1` | Enable the Vulkan validation layer (needs it installed). |
| `OCAK_VK_PIPELINE_CACHE=0` | Vulkan: do not keep the driver's compiled pipelines in `$XDG_CACHE_HOME/ocak/vk` between runs. |
| `OCAK_VK_TRACE_LAYERS=1`, `OCAK_CPU_TRACE_LAYERS=1` | Print statistics of the hidden state after every layer, to compare backends. |
| `OCAK_EXPERT_TRACE` | Diagnostic for Xing and Inkling on Vulkan: file that receives, for every decoded token, the routed expert ids of each layer slot (one byte per id, `n_used` per slot; the server prints the layout on the first token). For measuring routing skew and cache hit rates; slows decoding a little. Prefill is not traced. |
| `OCAK_EXPERT_STATS` | Qwen3-MoE and Gemma 4 MoE on Vulkan with the expert cache: print the cache's hit/miss totals, with the per-layer miss rate, every N decoded tokens (e.g. `300`). Qwen3-30B-A3B at the default setting measured a 17.6-18.9% miss rate over 6 different prompts, from 5% to 33% per layer. |
| `OCAK_SPLIT_TIMING=1` | Print the time each GPU of `--gpus` takes per step (a token, or a token with drafts), every 64 steps, and for each longer prompt. |
| `OCAK_SPLIT_OVERLAP=0` | The GPUs of `--gpus` take turns on prompts too, instead of one starting the next batch while the other finishes the last. Same results; for comparing. |
| `OCAK_DRAFT_GPU_FORCE` | For tests on a machine with one GPU: `1` gives the drafter its own context and copies even when `OCAK_DRAFT_GPU` is the model's own GPU. |

### Tests and benchmarks

`OCAK_TEST_MODEL`, `OCAK_HIP_TEST_MODEL` (model used by some ignored tests), `OCAK_BENCH_SHAPE` /
`OCAK_BENCH_TYPES` (matmul micro-benchmark shape `k,m,batch` and formats), `OCAK_TOK_MODEL` /
`OCAK_TOK_TEXT` (print token ids for comparisons with llama.cpp). See [DEVELOPMENT.md](DEVELOPMENT.md).
