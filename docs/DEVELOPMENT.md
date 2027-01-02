# Development

## Requirements

- **Rust**, stable (the CI pins 1.97.1 for clippy).
- **Vulkan 1.3** loader and driver with `shaderInt8`, `storageBuffer8BitAccess`
  and integer dot products. `shaderFloat16` is optional: without it prompts are slower and Qwen4 is not supported. Developed on Mesa RADV (RDNA 2); users run it on NVIDIA, Intel and AMD's Windows driver.
- **Shader compiler**: `glslc` (shaderc) or `glslangValidator`; `build.rs` compiles all kernels to
  SPIR-V in parallel. The packaged ones on Ubuntu 22.04 and 24.04 are too old
  (`GL_EXT_integer_dot_product`): use `glslc` from the [Vulkan SDK](https://vulkan.lunarg.com/).
  With `glslangValidator` on Windows, have `spirv-opt` (SPIRV-Tools) in the PATH too.
- *Optional* — HIP backend: the ROCm runtime and HIPRTC (`libamdhip64.so`, `libhiprtc.so` in the
  library path or `/opt/rocm/lib`; on Arch `hip-runtime-amd`). Nothing from ROCm is needed to
  build; it is loaded at run time. Tested on `gfx1031` (RX 6700 XT).
- *Optional* — parity oracle and llama.cpp bridge: a llama.cpp build in `$LLAMA_CPP_DIR`
  (default `~/llama.cpp`, needs `include/llama.h` and `build/bin/libllama.so`). Without it,
  `ocak parity-test` reports the oracle as unavailable and nothing else changes.

```bash
cargo build --release            # ocak and ocakd in target/release
```

## Where things are in `ocak-engine`

The engine and the two generic GPU executors are split by topic; the main file has the structs and the public interface.

- `engine.rs` (loading, `NativeEngine`): `engine/generate.rs` (one request, the decode loop), `slots.rs` (several requests at
  once), `prefix.rs` (snapshots, parked sequences, sliding-window leases), `memory.rs` (what fits: expert layers, KV pages,
  context), `drafts.rs`, `images.rs`, `json.rs`, `kv_file.rs` (prefixes on disk), `seq_file.rs` (a whole
  conversation on disk), `canvas.rs` (DiffusionGemma), `tests.rs`.
- `vk_exec.rs` (the `Executor` interface on Vulkan): `vk_exec/load.rs`, `layers.rs` (recording of all layers), `moe.rs`,
  `kv.rs`, `canvas.rs`, `lora.rs`.
- `hip_exec.rs`: `hip_exec/load.rs`, `decode.rs`, `prefill.rs`, `moe.rs`, `ops.rs`.

## Tests

```bash
cargo test --release --workspace
```

This runs the unit tests and the GPU kernel tests (every Vulkan kernel against the CPU
reference; HIP kernels too when the ROCm runtime is present). Tests that need model files look
in `~/models` and skip when a model is missing.

## Before pushing GPU-related changes

There is no GPU CI: changes to kernels, executors, the engine or speculative decoding are checked
locally with

```bash
ci/gpu_check.sh            # build, all tests, count-test and MTP losslessness on Vulkan and HIP
ci/gpu_check.sh --bench    # also benchmark every model against ci/bench-baseline*.md
```

After changing the KV layout, attention or `kv_write` shaders, also run the Vulkan kernel tests on the 4-bit caches
(`OCAK_KV_QUANT=q4` and `k8v4`, and after changes to the rotated ones `hq4`, `hk8v4` and `hk4v2`; a process-wide switch, so a separate run each); the default run covers the 8-bit one:

```bash
cargo test --release -p ocak-vk                                             # Q8
OCAK_KV_QUANT=k8v4 cargo test --release -p ocak-vk                          # K 8-bit, V 4-bit
OCAK_KV_QUANT=q4 cargo test --release -p ocak-vk                            # Q4
```

The HIP layouts have their own test (`cargo test --release -p ocak-hip hip_kv_layout`, which covers Q8, K8+V4 and Q4 in one run: kv_write bytes against the Vulkan layout, then decode, split-K, prefill and multi-slot attention).

`ocak kv-probe [--backend vk|hip] --model M --prompt-file F --out X.bin` dumps the logits after prefilling 25 / 50 / 75 / 100% of a text, so two
KV variants (or any numerics change) can be compared by cosine and KL; `OCAK_PARITY_CTX` enlarges the parity test's context.

`ocak depth-probe --model M --prompt-file F --out X.json --depths 1000,16000,60000` records the predictions at several
context lengths of one long text. `scripts/depth_compare.py ref URL X.json R.json` asks a running llama-server for the
same positions, and `scripts/depth_compare.py cmp R.json X.json` prints KL, top-1 agreement and the loss on the real next
token per depth. Run it for every new architecture: an error in the RoPE scaling or the sliding window barely shows on a
short prompt and ruins a long one. Compare a difference with what a harmless change (another batch size or expert
placement) does to the same engine before calling it a bug.

The models offered on a first start are the list in `crates/ocak-server/src/starter.rs`, best first; the picks come from
the real fit check on built-in copies of their headers. To add or replace one, run `scripts/starter_headers.py` on the
tested file, add the entry, and run `OCAK_STARTER_MODELS=~/models cargo test -p ocak-server starter -- --nocapture`: it
compares the copies with the files and prints the picks for a range of PCs.

Before a release (or after changing the server, model swapping or the multimodal paths), also soak the server:

```bash
ci/soak.sh 1                 # one hour of mixed load against its own ocakd (port 18110); ci/soak.sh 8 for overnight
ci/soak.sh 0.1 --only image-gemma4,audio-chat-gemma4 --workers 2    # a subset
```

It runs several workers over chats (streaming or not), images, audio, documents (text and scanned PDFs), speech to text,
attachments, estimates, admin calls and clients that hang up mid-stream, across four models so the server swaps models
constantly, and checks every answer for a keyword. It samples the server's memory, file descriptors, threads and VRAM and
probes decode speed every few minutes. It fails on wrong answers, errors, a dead server, or memory / fd / thread growth
or a decode slowdown over the run. It also logs GPU board power (sampled every 2 s) and reports average, peak and kWh at the end (GPU only, not CPU / RAM / fans). Logs go to `~/.local/state/ocak/soak-<date>.log`. (It found a race where a request
was rendered with another model's chat template when a model swap came between loading and rendering.)

The checks:

- **`ocak count-test`**: every native model must continue "Counting: 1, 2, …, N," correctly at
  N = 20 and 120 (catches broken attention, RoPE and KV handling at longer contexts).
- **`ci/mtp_lossless.sh vk|hip`**: greedy output must be identical with speculative decoding on
  and off. The decode and verify paths must stay bit-identical: same kernels, same reduction
  order (changing a norm kernel's thread count has broken this before).
- **Benchmarks** (`--bench`): fails when a model is more than 25% below its baseline. Run it with
  the GPU otherwise idle. Models that spill to host memory (Qwen3.8-27B, Xing, Inkling) depend on
  the VRAM free at load (desktop, browser): their baseline rows were re-measured with a desktop
  session running (2026-12-07), so a run with more free VRAM beats them and one with less can fall
  below them (Qwen3.8-27B Q2_K: 55.7 tok/s with all 64 layers resident, 30 with 53).

For kernel changes, also compare greedy output against the previous build on a few models
(numerics changes, e.g. a different summation order, may legitimately change the text; check it
stays coherent and `count-test` passes), and run once with `OCAK_VK_VALIDATION=1` (Vulkan
validation layer) after changing pipelines, push constants or synchronization.

## CI

`ci/local_check.sh` runs the same checks on your PC in about half a minute once everything is built (more after changes to
many crates). It skips the tests that load real models from `~/models`; `--full` includes them (about 5 minutes more on
an RX 6700 XT). Use `--full` for changes to the engine, executors or kernels.

GitHub Actions (`.github/workflows/ci.yml`) runs on every push on a GitHub-hosted machine:
formatting, clippy with warnings as errors, a check without the GPU features, the third-party licence list, the tests that
need neither a GPU nor models (`cargo test --workspace --exclude ocak-vk`), the shaders' shared-memory limits, and a Windows build with its tests.

The clippy command used there:

```bash
cargo clippy --workspace --all-targets -- -A clippy::too_many_arguments \
  -A clippy::needless_range_loop -A clippy::type_complexity -D warnings
```

`cargo test -p ocak-vk --lib -- shader_limits` reads the compiled shaders and fails when one needs more shared memory
than 32 KB without being listed as having a smaller build (AMD allows 64 KB, NVIDIA 48 KB, and drivers do not report
it). Run the GPU tests with `OCAK_NO_FDOT2=1 OCAK_VK_SHARED_MAX=49152` (or `32768`) to use the builds other GPUs get.

`.github/workflows/audit.yml` runs `cargo audit` when the dependencies change and every Monday. Release packages include
`THIRD-PARTY-LICENSES.txt`, written by `ci/third_party_licenses.py`.

## Performance work

[PERFORMANCE.md](PERFORMANCE.md) is the log of every optimization tried, with measurements, and
describes the tools:

- `OCAK_GPU_PROFILE=1` (or `=grid`) with `ocak run` / `ocak bench`: GPU time per kernel.
  Profiling serializes dispatches, so it understates gains that come from kernels overlapping;
  confirm with alternating wall-clock runs of the old and new build.
- `GGML_VK_PERF_LOGGER=1 llama-bench -p 512 -n 0` for llama.cpp's per-operation times on the
  same card.
- `cargo test --release -p ocak-vk vk_qmm_tiled_bench -- --ignored --nocapture` (matmul
  micro-benchmark; `OCAK_BENCH_SHAPE=k,m,batch`, `OCAK_BENCH_TYPES=Q4K,Q6K`).
- `MESA_SHADER_CACHE_DISABLE=true RADV_DEBUG=shaders,shaderstats` for register use and ISA.

- `scripts/compare_builds.py OLD NEW model.gguf ...`: prompt and decode speed of two builds (or one build with and
  without a setting, `--new-env NAME=VALUE`) on a short, a code-copying and a long prompt, and whether the text is the same.

Add a line to PERFORMANCE.md for every experiment, including the ones that did not work.

## Comparing tokenization with llama.cpp

```bash
OCAK_TOK_MODEL=~/models/Qwen3.5-4B-Q4_K_M.gguf OCAK_TOK_TEXT="नमस्ते दुनिया" \
  cargo test --release -p ocak-tok print_ids -- --ignored --nocapture
~/llama.cpp/build/bin/llama-tokenize -m ~/models/Qwen3.5-4B-Q4_K_M.gguf -p "नमस्ते दुनिया" --ids --no-bos --log-disable
```

- **`OCAK_HIP_PROFILE=1`**: per-kernel wall time on the HIP backend (synchronizes after every launch, so it slows the run; the top kernels are printed at exit). The Vulkan equivalent is `OCAK_GPU_PROFILE=1`.

## Nightly GPU check

There is no GPU CI runner, so regressions in kernels, executors and MTP are caught by a nightly
`ci/gpu_check.sh` run from a systemd user timer:

```bash
mkdir -p ~/.config/systemd/user
cp packaging/systemd/ocak-gpu-check.{service,timer} ~/.config/systemd/user/
# edit the checkout path in the .service, and OnCalendar in the .timer (default 04:30)
systemctl --user daemon-reload
systemctl --user enable --now ocak-gpu-check.timer
systemctl --user list-timers ocak-gpu-check.timer      # next run
journalctl --user -u ocak-gpu-check.service            # last run
```

`ci/nightly_gpu_check.sh` skips the night (logged in `~/.local/state/ocak/nightly.log`) when the GPU is
more than 10% busy, more than 3000 MiB of VRAM is in use (`OCAK_NIGHTLY_MAX_VRAM_MB`), or an `ocak` /
llama process is running; otherwise it writes the full log to `~/.local/state/ocak/gpu-check-DATE.log` and
sends a desktop notification on failure. Missed runs are not caught up after boot (`Persistent=false`),
because that is when the machine is in use.

## Known gaps

Decided against, or not possible here, with the reason:

- **Xing concurrent requests**: a separate MoE executor that keeps no exportable recurrent state;
  batching it is a rewrite, and with experts partly in host memory a batch gains little (Inkling-2-Mini, which has slots, is
  7-20% slower in total with 2 to 8 chats on a 12 GB card than one after another; they start within 1-5 s instead of 3-21).
- **HIP Q8 KV for head sizes that are not a multiple of 32**: the HIP Q8 KV layout is opt-in
  (`OCAK_HIP_Q8_KV=1`, or `OCAK_KV_QUANT` with one of `q8`, `k8v4`, `hk8v4`, `q4`, `hq4`, `hk4v2`) and falls back to FP16 for such heads (checked at load). Supporting them means a
  padded per-head layout in every writer and reader kernel, for models that are rare.
- **Vulkan `Recorder` buffer lifetimes**: a recording is consumed by `finish_and_wait` in the scope that
  owns its buffers. Making the compiler prove it (`&'a Buffer` on every op) was tried: it only fails on
  the read-back paths that mutate `self.logits` / `self.hidden` while the recorder borrows `self`, so it
  needs the decode paths restructured for no behavioural gain. Not done.
- **Vulkan / HIP executor duplication**: both backends implement the same layer loop against different
  kernel APIs; a shared layer-graph description would remove it but touches every hot path and both
  benchmarks' tuning. Not done.
- **Published builds have less optimized shaders than local ones** (checked on v0.19.0): the Windows release compiles
  all shaders with `glslangValidator`, without an optimizer (except the `*s_p16` and `*s16_p16` builds of `attention_prefill_rows.comp`
  and the `attn_sparse.comp` ones without mixed-float dot, which need `spirv-opt` for AMD's Windows driver), and the Linux release uses `glslc` from shaderc 2026.1, whose
  `-O` fails on the 32 mixed-float-dot shaders, so those stay unoptimized. On RADV this makes no difference (same speed
  on 7 models, same results within rounding: the driver optimizes them itself). The effect on the other shaders is
  not measured with AMD's Windows driver, nor on NVIDIA or Intel. If Windows speeds look low, try running `spirv-opt -O` on
  the shaders in the release build.
- **Intel and NVIDIA GPUs**: no hardware here, so changes to their kernels are tested by running them on AMD
  (`OCAK_ATTN_QREG=light`, `OCAK_NO_FDOT2=1`, `OCAK_VK_SHARED_MAX`) or on lavapipe (16-lane subgroups), and on real cards by users. HIP is AMD-only.
- **HIP on RDNA3 / RDNA4**: all kernel modules compile for gfx1100 and gfx1201 through a source rewrite applied only
  on those targets (`prelude::portable_for_rdna3`). Run on an RX 9060 XT (gfx1200); never run on RDNA3 or gfx1201.
- **Vulkan memory sub-allocation** (suggested in a review): not done. The largest models here have ~1000 tensors, so
  ~1100 `vkAllocateMemory` calls against a driver limit of 4096 (NVIDIA, AMD and Intel all report at least that),
  and per-allocation padding is a fraction of a percent of VRAM. A sub-allocator also has to give blocks back when a
  model unloads (blocks referenced weakly, tails wasted), which costs about what it saves. Revisit if a model with
  more than ~3000 tensors shows up.
- **Vulkan `VkContext::begin`**: the engine uses `try_begin` and returns an error on a lost device; the
  panicking `begin` remains for tests.

## Notes on models and features

How each was built, what it was checked against, and what is missing:

- **Vision (Qwen3-VL, Qwen3.5 family, Qwen4)**: image requests draft with the MTP head (warmed from the text after the last image; Qwen4: 82% of drafts accepted on a chart question against 87% on text), prompt-lookup speculation and slot batching work, and the GPU vision encoder is built for
  64- and 72-wide attention heads (Qwen3-VL 2B/4B and 8B; other widths fall back to the CPU encoder). See [history/vision.md](history/vision.md).
- **Vision (Gemma 3 / Gemma 4)**: `vision_gemma.rs` (CPU reference for the `gemma4v`, `gemma4uv` and `gemma3`
  projectors, checked against llama.cpp `llama-mtmd-debug` to 0.005-0.03 % of the checksum) and `vision_gemma_vk.rs`
  (the transformer blocks on Vulkan; patch embedding, pooling and projection stay on the CPU). Image tokens take plain
  RoPE positions; on Gemma 3 and Gemma 4 12B+ they attend to each other in both directions (`vis_end` in the
  prefill attention kernels on Vulkan and HIP, llama.cpp `mtmd_decode_use_non_causal`), so one image must be a
  single prefill batch and is capped at 256 tokens. Gemma 4 image rows take the per-layer token row of token 0, as
  llama.cpp does. The CPU executor takes images too (`CpuExec::forward_image_batch`): a bidirectional block runs layer
  by layer (every token's key and value first, then every token attends to the whole block, `attention_swa_cap_vis`),
  causal blocks and audio go token by token; checked with Gemma 3 4B and Gemma 4 E2B (pictures, JFK clip), not with
  the 12B+ models, which are too slow there.
- **Audio (Gemma 4)**: `audio/gemma.rs` (CPU reference) and `audio/gemma_vk.rs` (the conformer blocks on Vulkan, cosine
  0.9998+ against the CPU; the log-mel, subsampling convolutions and output projections stay on the CPU): the `gemma4a` conformer (E2B / E4B: log-mel, two stride-2 convolutions,
  12 blocks of half-step FFN, chunked local attention with relative positions and a 50 soft cap, depthwise causal
  convolution) and the `gemma4ua` raw-frame embedder (12B), checked against libmtmd `mtmd_encode_chunk` embeddings
  (worst token cosine 0.99993 on an 11 s speech clip, also across the 30 s segment boundary). Audio rows are causal
  (`Executor::set_media_audio`), plain RoPE positions, `<|audio|>` expanded like the image placeholder. WAV through the
  built-in parser; MP3 / FLAC / Ogg Vorbis / AAC-LC / ALAC (MP4, raw ADTS) / WebM through `symphonia` and Opus (Ogg,
  WebM) through the pure-Rust `opus-decoder` on symphonia's packets, honouring the OpusHead pre-skip
  (`audio::decode::decode_audio_mono_16k`; checked against ffmpeg's libopus decode: 78 dB SNR, SILK bit-exact, and against
  ffmpeg's AAC / Vorbis decodes at 44 dB; fixtures in `crates/ocak-engine/tests/fixtures/audio`). Known limits: MP4
  edit lists are not applied (M4A keeps its ~23 ms encoder delay), HE-AAC with implicit (in-band) SBR decodes at the
  core rate without a warning, and `opus-decoder` panics in debug builds on some 60 ms CELT frames (an overflowing
  shift in the collapse mask; harmless in release, and caught either way). The Qwen3-ASR
  `/v1/audio/transcriptions` route reads the multipart `file` part (or a raw body) with any of these. Encoding: ~0.3 s per 30 s on Vulkan, ~3.3 s on the CPU.
- **Whisper (`whisper`)**: `audio/whisper.rs` (CPU decoder, Vulkan decoder, windows and timestamp rules after OpenAI's code)
  and `audio/encoder.rs` (the encoder, CPU and Vulkan, shared with Qwen3-ASR). Same text as whisper.cpp on short clips; on 20
  minutes of an audiobook 96% of the book's words with no gaps. GPU against CPU: `audio::whisper::tests::gpu_matches_cpu` with
  `OCAK_TEST_WHISPER_MODEL`. Not done: translation to English, word timestamps, the text of the last window as context,
  and whisper.cpp's own `ggml-*.bin` files.
- **Parakeet (`parakeet`)**: `audio/parakeet.rs` (LSTM predictor, joint network and greedy TDT decoding, always on the CPU) and
  `audio/conformer.rs` (mel frames, strided convolutions and conformer blocks, CPU and Vulkan: `conv2d_s2.comp`,
  `attention_rel.comp`, `conformer_conv.comp`). Pieces of 30 s cut in pauses: 20 to 60 s give the same accuracy, 120 s skipped
  words. GPU against CPU: `audio::parakeet::tests::gpu_matches_cpu` with `OCAK_TEST_PARAKEET_MODEL`. Only v3 Q8_0 was tested. 
- **Cohere Transcribe (`cohere_v2`)**: `audio/cohere.rs` (decoder with cross attention, CPU and Vulkan) on the same
  `audio/conformer.rs` (`attention_rel.comp` without REL, `qk_norm_rope.comp`, `attention_one.comp` with WIDE). Sentence times
  come from a forced alignment with the CTC head; transcribe.cpp's port was the reference for the prompt and the layers.
  GPU against CPU: `audio::cohere::tests::gpu_matches_cpu` with `OCAK_TEST_COHERE_MODEL`. Not done: the "clean" transcript
  style, word times and the 10 ms boundary head.
- **Kokoro (`kokoro`)**: `audio/kokoro.rs` (phoneme encoder, prosody, vocoder), `audio/conv.rs` (AVX2 convolutions, also used as
  matrix products, there and in `text_encoder.rs`) and `audio/tts.rs` (cutting the text, WAV). English becomes phonemes in the model's own `tts` template with
  its dictionaries; `ocak_tok::tts` has llama.cpp's three functions for that. Checked against llama.cpp fd36a77: the same phonemes on
  5302 of 5308 lines of documentation text (the other 6 all have the unknown word "KleidiAI"), the same number of samples,
  and waveforms that differ less than those of llama.cpp with and without its random noise. Qwen3-ASR writes the same words for both.
  MP3 is `chelys-mp3` (MIT, no `unsafe`): at 96 kbit/s closer to the original than LAME (SNR 34 against 22 dB), 80x real time.
  Not done: text in other languages, a GPU version.
- **MiniCPM-o 5.5's audio input**: `audio/minicpmo/listen.rs` (Whisper's mel and encoder with a chunked attention mask, projector, mean of
  5 rows). `scripts/minicpmo_audio_reference.py` writes reference values from PyTorch: relative difference below 1e-5 on clips of
  5, 47 and 142 s, CPU and Vulkan. Tests: `OCAK_TEST_MINICPMO_AUDIO=<audio GGUF> OCAK_TEST_MINICPMO_AUDIO_REF=<its output folder>`.
- **MiniCPM-o 5.5's video input**: `ocak-server/src/video.rs` gets the pictures and the sound, `MiniCpmVisionEncoder::video` joins
  them to one group that stands for one `<image>` token, like a picture with slices. Order and positions follow the reference's
  omni mode (nothing between the pictures, no picture numbers); a test holds positions computed with OpenBMB's `mrope_canvas.py`.
- **MiniCPM-o 5.5's speech output**: `audio/minicpmo/` (text and hidden states to speech codes, codes to audio; CPU). `GenRequest::hiddens`
  hands out every token of a reply with its hidden state, and `ocak-server/src/voice.rs` speaks them in pieces of ten while the
  text is still being written. [history/minicpmo-speech.md](history/minicpmo-speech.md) has the numbers and what is missing.
- **MiniCPM-o 5.5's live conversation**: `engine/live.rs` and `ocak-server/src/routes/realtime.rs`, with tests on a fake backend that notices
  a wrong position or recurrent state. The WebSocket is axum's (`tungstenite`).
- **Text encoders (`bert`, `nomic-bert`)**: `text_encoder.rs` on the matrix products of `audio/conv.rs`, and the WordPiece and
  unigram tokenizers in `ocak_tok::encoder_vocab`. Checked against llama.cpp fd36a77: cosine 1.0000 on F16 files, 0.999 on Q8_0
  (llama.cpp also rounds the activations there). WordPiece gives the same tokens as Hugging Face's `tokenizers` on 455 KB
  of docs and random text in many scripts, where llama.cpp differs on some accents; unigram the same as llama.cpp. Pairs of texts are
  joined as in training (second token type, end marks), which llama.cpp leaves out for BERT: ms-marco-MiniLM-L6 gives the
  scores on its model card (8.604 and -4.310; card 8.607 and -4.320). EmbeddingGemma (`gemma_encoder.rs`) shares all but the
  layers: cosine 0.9994-0.9999 against llama.cpp 5b90097 on Q8_0 files, up to 1800 tokens. Not done: EmbeddingGemma 2's
  pictures and audio, a GPU version, `jina-bert-v2`, ModernBERT.
- **Decision models**: `decision.rs` (questions, prompts, labels, answers) and `NativeEngine::prompt_logits`. Models with
  `attention.causal` = false read the prompt in one batch with `Executor::forward_both_ways`; in LFM3 only the layers without a
  sliding window look ahead. Checked against llama.cpp fd36a77 on 6 requests with 20 questions, up to 3000 tokens each
  (`set_size` 1): the same prompt lengths and answers, probabilities within 0.013 on d1-2B Q8_0, 0.027 on T-Decision-1-2B Q4_K_M
  and 0.005 on Nemotron 3.5 Decision 8B Q4_K_M (17 questions) on Vulkan. lev and nimble only on ggml-org's tiny random models; openjev and lfm2-d1
  untested. Control tokens spelled in a request get a zero-width space, for every type (llama.cpp: d1 only).
- **Qwen3-Reranker**: `NativeEngine::score_document`, the classifier on the last hidden state of the file's own rerank prompt.
- **Qwen3-MoE (`qwen3moe`)**: runs on Vulkan (decode, prefill, slots, prompt-lookup drafts), HIP and the CPU executor. On a 12 GB card the
  experts of the last N layers (N from free VRAM, `OCAK_N_CPU_MOE` overrides) stay in host-visible memory and are
  read over PCIe by the small-batch matvecs; prefill (batches of 32+) DMA-copies a layer's experts into a VRAM
  staging buffer and runs the expert-grouped tiled matmuls. Qwen3-30B-A3B Q4_K_M with 24 of 48 layers host-resident:
  ~34 tok/s decode, ~480 tok/s prefill. Dense layers among the routed ones (`mlp_only_layers`) are rejected at load.
- **LFM2 MoE (`lfm2moe`)** and **Spark X2.5 (`spark2_5`)**: `ArchSpec` entries on the generic executors. Checked against
  llama.cpp (CPU) with `depth-probe` on 32 tokens per depth. Spark 4B Q4_K_XL: KL 0.001-0.002 at 300 to 4000 tokens on CPU
  and Vulkan. LFM2.5-8B-A1B: 0.0027 with BF16 (all top-1 equal), but 0.009-0.012 with Q8_0 and 0.015-0.035 with Q4_K_M: its
  router reacts to rounding, our own CPU and Vulkan runs differ by 0.014 there. Experts in host memory give the same
  logits as in VRAM. LFM2.5-24B-A2B Q4_K_M: 0.04 against llama.cpp, 0.023 between our Vulkan and CPU runs. Not tested:
  Spark 1.7B and X2.6.
- **Dory 2.0 (`dory2`)**: `dory2_exec.rs` (configuration, loop conditioning, CPU reference) and `dory2_vk.rs`. The
  condition of a layer depends only on the loop number and the loop count, so scale, shift, gate and adapter gate are
  computed on the CPU at load, one set per layer and loop (`LoopPlan`); on the GPU they are vectors of `loop_norm`,
  `loop_entry` and `loop_exit`. `gdp_step_kh` is NemoChonk's `gdp_step` with key heads shared by groups of value heads.
  Checked against llama.cpp PR #32766 (CPU, Q4_K_M) with `depth-probe`: KL 0.002-0.006 and nearly the same loss at 3 to 6000
  tokens (BF16: 0.0002-0.0006, all top-1 equal), Vulkan against our CPU 0.0006-0.0011. Drafting with one loop (NVIDIA's self-speculation) is not implemented: a
  one-loop token costs 9 ms of the 21 ms of a four-loop one on an RX 6700 XT, which leaves next to nothing to win.
- **ZAYA1 (`zaya1`)**: `zaya_exec.rs` (configuration, draft heads, CPU reference) and `zaya_vk.rs`. The state of a layer
  is the raw q, k, v rows of the last two tokens. Checked against llama.cpp (CPU, Q4_K_M) with `depth-probe`, 32 tokens at
  30, 1000 and 6000: median KL 0.008 on Vulkan and 0.012 on the CPU, mean 0.01-0.05. The router reacts to rounding: another
  prefill chunk gives a mean of 0.02 against ourselves. A canvas (mask rows for drafting) shares a pass with the verified
  tokens: its keys and values take the KV positions after the first token, its rows attend, then the verified tokens
  overwrite them, so no attention kernel had to change (`Executor::self_draft`). Drafts and their logits match the CPU in
  `zaya_cpu_and_vk_match`. Why drafting loses on an RX 6700 XT: 18 to 24 rows pick about 12 different experts per layer,
  which is mostly reading weights; a pass takes 32 ms with 7 drafts, a plain step 5.2 ms. In one shader a workgroup reads
  only about 7 KB/us, so small matrices belong in the ordinary matmul kernels (the router as one shader took 46 us, as
  five dispatches 15).
- **DiffusionGemma (`diffusion-gemma`)**: the Gemma 4 code of the generic executors with a second set of layer output
  scales: the prompt and finished blocks use `enc_layer_output_scale`, a canvas `layer_output_scale`. A canvas pass writes
  its K/V to the positions after the text, and every row attends to all of them. The sliding window of all rows is the one
  of the first row; on the GPU it starts at a page, so up to 15 more keys are visible (exact on the CPU). The guess of the
  last step is fed back as a mean of embeddings; only tokens with a probability of at least 1/2048 count
  (`canvas::SOFT_MIN`), 1/65536 needed as many steps. The noise is a hash of seed, position and token, the same on the CPU
  and in `canvas_sample.comp`. Experts in host memory: a canvas uses most of them, so the pass copies the listed ones to
  VRAM layer by layer (`moe_stage_listed`) and there is no expert cache; more layers are resident instead. Tests:
  `canvas_cpu_and_vk_match`, `vk_canvas_sample_and_soft_embedding`. The GGUF has only the canvas length, the other sampler
  settings are the defaults of Google's release (`CanvasConfig`). Not compared with another implementation's logits.
- **Nemotron-Labs-Diffusion (`mistral3` with `nemotron_labs.*` keys, or `dream`)**: the generic executors;
  `ModelConfig::mask_drafts` switches on `VkExec::self_draft`. The drafting pass writes to the KV positions that the
  verification then overwrites. Its tokens see each other because each row attends with the key count of the last one, so
  no kernel had to change. Checked against NVIDIA's code (f32, CPU, blocks of 8, 128 greedy tokens): 3.58 and 4.64 tokens per step there, 3.5
  and 5.3 here with Q4_K_M; with the adapter 3.69 and 5.08, 3.8 and 5.6. `dream` files come without the YaRN log multiplier
  and the query scale, `config.rs` fills them in. The 8B sometimes writes a stray `</think>` in a direct answer, with and
  without drafts; what stands before it is then shown as reasoning. Not implemented: answers by diffusion alone (`generate`
  in NVIDIA's code), whose text differs from normal decoding.
- **Ministral 3 query scale** (`attention.temperature_scale`, `ModelConfig::query_scale`): queries are multiplied by
  `1 + scale * ln(1 + floor(pos / original context))`, on Vulkan and the CPU. HIP does not, so it is slightly off beyond the
  original context (16K).
- **GigaChat 4 (`gigachat4`)** and **Raon-1 (`raon1`)**: `delta_mla_exec.rs` (configuration, CPU reference) and
  `delta_mla_vk.rs`: DeltaNet layers (`gdp_step_kh`; `gdp_step_vd` with Raon's decay per channel and write gate) and MLA
  layers on `mla_attn` / `mla_mha_prefill`. `helmert_streams` mixes Raon's four residual streams, `gated_norm` is
  GigaChat's norm, `glu_limited` both clamped activations. Checked against llama.cpp (CPU, Q4_K_M) with `depth-probe`, 32
  tokens per depth: GigaChat KL 0.009 / 0.023 / 0.012 at 300 / 1500 / 4000 tokens (top-1 equal on 31-32), Raon 0.003 /
  0.003 / 0.006; our CPU 0.009 and 0.003 at 300. `delta_mla_cpu_and_vk_match` runs both on small synthetic models. The
  per-head key projection reads 128 of every 192 query values: its input stride is the key width, not the matrix width.
  GigaChat's MTP head (`delta_mla_vk/mtp.rs`) drafts through `Executor::self_draft`, so the engine times drafted against
  plain steps and prompt lookup stays available. The executor keeps the last 256 outputs on the GPU; the head catches up on
  them when it drafts, in a KV cache of its own that may start anywhere. It uses the model's token tables: its own copies
  in the file are the same tables in Q8_0. Verified rows go through the MLA layers one by one, because `mla_attn_batch`
  splits the keys by the number of rows, which changes the rounding (greedy text would differ from plain decoding).
- **Ling 3.0 (`bailingmoe3`)** uses the same executor: Raon's delta layers with a full-rank decay, slopes of the opposite
  sign in the file and no write gate (zeros on the GPU), one MLA gate per head, and grouped routing (`moe_topk_groups`: the
  experts of the 4 best of 8 groups, a group scored by its two best). Without the groups the text still looks fine, but the
  probabilities differ from llama.cpp's. With them the first-token log-probabilities of four prompts are as close to
  llama.cpp 5b90097 (Vulkan and CPU, Q4_K_M) as those two are to each other.
- **Flint (`flint`)**, **Aion / Relic-Y2K (`aion`)** and **SenseNova Loop (`sensenova_loop`)**: `ArchSpec` entries on the
  generic executors. Same check: Loop KL 0.009-0.012, Relic 0.0003-0.001. Loop's two residual streams are `two_streams`.
  Flint Q4_K_M: 0.01-0.025 at 300 to 700 tokens, but 0.1-0.7 on windows that hold a few unstable tokens (KL above 1 on
  each of them). Our exact CPU, integer CPU and Vulkan runs disagree with each other by as much on the same tokens, so
  this looks like its router reacting to rounding; it was not confirmed with a higher-precision file (43 GB in Q8_0).
- **Hy-MT2 (`hunyuan-dense`, `hy_v3`)**: `ArchSpec` entries. The dense models normalize queries and keys after RoPE
  (`qk_norm_after_rope`); the MoE one has no `leading_dense_block_count` in its file (taken from the first layer with a
  router) and calls the router bias `exp_probs_b` without `.bias` (`router_bias_name`). Same token ids and the same greedy
  text as llama.cpp 5b90097 in 10 of 12 test chats; the other two choose a different wording later on.
- **Granite (`granite`, `granitemoe`)**: `ArchSpec` entries. `GraniteScales` (`config.rs`) turns the four constants into
  what the executors have: the residual scale goes away with the embedding scale and the norms' epsilon divided by it,
  the attention scale rides on the RoPE table's magnitude, the logit scale is folded into the final norm. KL against
  llama.cpp: 0.0001 to 0.0015 with BF16 weights, 0.01 to 0.03 with Q4_K_M. **Granite 4.0-H (`granitehybrid`)** runs on the
  Nemotron-H executors: one of its blocks is two of their ops, the FFNs have a SiLU gate and a softmax router. H-350M BF16
  0.0001 to 0.0004, H-Tiny Q4_K_M 0.005 to 0.015 with the experts in VRAM, in host memory with and without the cache, and
  on the CPU; H-Small Q4_K_M 0.002 to 0.006, H-1B and H-Micro 0.005 to 0.02 on Vulkan and the CPU.
- **Nemotron-H and Granite 4.0-H on the CPU** (`nemotron_h_exec.rs`): one path for single tokens and prompt chunks (64
  tokens, 128 with experts). The Mamba2 scan runs one head after the other over the whole chunk, heads in parallel
  (`ops::ssm_scan_row`), and each expert reads its weights once for all of its tokens (`routed_experts`, also used by the
  Vulkan path for Granite's experts on the CPU). Ryzen 5 5600, Q4_K_M, 1354-token prompt, prompt / decode tok/s before
  and after: H-1B 24 / 22 -> 218 / 33, H-Micro 15 / 13 -> 104 / 17, H-Tiny 24 / 20 -> 193 / 31. Vulkan with half of
  H-Tiny's experts on the CPU: prompts 407 -> 769 tok/s, same text.
- **Nemotron-H (`nemotron_h_moe`, `nemotron_h`)**: `nemotron_h_exec.rs` (CPU reference) and `nemotron_h_vk.rs`
  (Vulkan): Mamba2 layers with `mamba2_conv` (strided xBC input, conv bias) and `mamba2_scan` (one workgroup per head,
  the state in registers, the `D` skip and `silu(z)` gate fused; head_dim <= 64, d_state <= 128), no-RoPE GQA on the
  paged KV kernels, `ReLU²` experts placed VRAM -> GTT -> CPU like NemoChonk. Nemotron 3 Nano 30B-A3B Q4_K_M against
  llama.cpp (oracle `parity-test`): logit cosine 0.997-0.9999 on four prompts for Vulkan and for the CPU (Vulkan vs CPU
  0.9988-0.9997; the three disagree by about the same amount, also with `OCAK_QMV_INT8=0 OCAK_MMQ=0`), same top-1
  except one near-tie on the CPU (0.1 logit gap; Vulkan and llama.cpp agree there); count-test, counting to 1500
  (7.9k tokens) and a 5.4k-token needle pass; greedy text is identical with every expert placement (LRU slots on
  and off, 7 layers on the CPU) and across server requests (the recurrent state is reset per request). Chat renders the model's own
  template (`<think>\n` opened by the prompt, the system turn always present, tools declared in its XML layout) and
  tool calls use the Qwen4 dialect; that template needed `none is iterable` to be false, as in Python Jinja. No HIP
  path (`--backend hip` loads Vulkan), no MTP; slots on Vulkan (`seq_store.rs`); prefill submissions hold at most 8 layers
  (`OCAK_NEMOTRON_PREFILL_SPLIT`), fewer when they would run long (`SubmitPacer`), chunk `OCAK_NEMOTRON_PB` (1024). Decode is bound by expert reads over PCIe, so VRAM
  layers are demoted to GTT until each GTT layer has `OCAK_NEMOTRON_CACHE_SLOTS` (24) LRU slots: 7 VRAM + 16 GTT with
  30 slots decodes 51 tok/s on generated text against 42 with 10 + 13 and 7 slots, for ~10% of prefill. Dense
  `nemotron_h` is untested (no model here); Mamba2 shapes beyond the kernels (head_dim > 64 or d_state > 128)
  fall back to the CPU executor. Nemotron 3.5 Bolt 74B-A9B (NVIDIA's 24GB GGUF: NVFP4 `ssm_in` / `ssm_out` with
  scalar `.scale` tensors, IQ2_XXS latent experts, 240-496 experts and 1536-2560 FFN widths per layer, 9 used per
  layer given as an array) runs on the same executors: logit cosine 0.999998-0.999999 against llama.cpp on three
  prompts for Vulkan and the CPU, same top-3; count-test, counting to 1500 and the 5.4k needle pass; chat (391) and the
  full tool cycle work. Per-expert `.scale` tensors and differing per-layer `expert_used_count` are rejected at load.
- **Gemma 4 (`gemma4`)**: E2B, E4B, 12B, 26B-A4B (MoE), and 31B run on Vulkan, on the HIP executor (26B-A4B spills routed experts with the VRAM expert cache when needed; 31B dense falls back to Vulkan when it exceeds free VRAM) and on
  the CPU (HIP: wide-head kernels in a second `HipDenseOps` module compiled with `-DHD_WIDE`, 32-way split-K for the
  512-wide layers; E4B ~57 tok/s short / 44 tok/s at 8k tokens vs 78 / 71 on Vulkan, same text as llama.cpp).
  Every step, including single-token decode, goes through the batched layer loop (batch of
  one): prompt-lookup drafts work (3x on repetitive text) and concurrent requests decode as one batch, one row per slot with its own position and page table (split-K attention is on: 8k-token decode 24 -> 71 tok/s on E4B). The 512-wide
  global heads use `attention.comp` built with `NJ=8` (the plain attention kernel with 8 register slots per lane, one workgroup
  per head and token). The attention scale 1.0 is folded into the query-norm weights at load. Verified against
  llama.cpp (logit cosine > 0.9987, greedy text, tokenizer incl. the new `gemma4` BPE, sliding window past 512
  tokens). Image and audio input work (see the Gemma vision and audio entries above).
  26B-A4B (MoE: a dense MLP next to 128 fused gate|up experts, scaled-norm router, per-expert output scales) uses
  the Qwen3-MoE expert machinery on Vulkan and HIP (experts of the last N layers in host memory, grouped matmuls / expert caches):
  ~33 tok/s decode on Vulkan on the 12 GB card, same greedy text as llama.cpp up to near-ties; it needs Q5_1 (added to the
  CPU and Vulkan kernels) and runs on the CPU reference executor as well. 31B (18 GB dense) runs with the layers that do
  not fit in free VRAM kept in host-visible memory (`ocak: weights exceed free VRAM`, generic for every dense
  model): ~2.6 tok/s here, output identical to llama.cpp.
- **Bienenelfe (`bienenelfe1`, added 2026-12-19)**: Aleph Alpha's Bienenelfe-Mini (12B, 384 experts of width 192,
  6 routed + 1 shared) runs on Vulkan and the CPU executor (HIP falls back to Vulkan: its router kernel stops at 256
  experts). It reuses the `PeriodicSwa` layout with the per-layer `sliding_window_pattern` array: 513-token
  sliding-window layers with RoPE, global layers without positional encoding (`nope_global`: `n_rot = 0`, the rope
  dispatch is skipped), Gemma-style sandwich norms, QK-norm, and a sigmoid router whose selection bias is added to the
  raw logit (`router_bias_on_logit`, `moe_topk` mode 2) with unnormalized sigmoid weights. Verified against llama.cpp
  (logit cosine 0.9994-0.99995 Vulkan, 0.9996-0.9999 CPU over six prompts, one prompt at 0.998 Vulkan; CPU greedy text identical to
  llama.cpp's CPU run, greedy text unchanged with 20 layers' experts in host memory (expert cache on and off), needle 3.5k tokens back and counting to 1500 correct on
  both backends, chat template with reasoning and tool calls). Q4_K_M on the 12 GB card: 4.6k tok/s prefill at 512
  tokens, 4.1k at 4096 (llama.cpp 4.9k / 4.0k), ~198 tok/s decode (llama.cpp 263: the gap is launch-bound small
  matvecs, about 40 dispatches per layer). Bienenelfe-1.1 has the same architecture but was not run here.
- **Gemma 3**: 1B and 4B are verified against llama.cpp (greedy text, logits, sliding window past 1024 tokens,
  tokenizer, chat template). 27B is supported too (its query scale `1/sqrt(n_embd/n_head)` is folded into the
  query-norm weights at load; ~3.5 tok/s here with half the weights in host memory); the 4B+ models take images (see above). On HIP prompt-lookup drafts are off for
  models with post-norms (Gemma, LFM3): the decode path fuses post-norm + residual + norm + Q8 quantize and the
  batched verify pass does not reproduce it bit for bit, so drafts would not be lossless. Vulkan has no such gap.
- **Phi-3, OLMo 2, Gemma 2 (added 2026-12-02, see [history/compatibility-sweep.md](history/compatibility-sweep.md))**: Phi-3, OLMo 2,
  and Gemma 2 all run on Vulkan, HIP and CPU. Attention logit soft-capping runs in all attention kernels on both Vulkan (including flash prefill `attention_prefill.comp`) and HIP (split-K, flash prefill, plain, and slots). Gemma 2 27B is rejected (its query scale cannot be folded into QK-norm weights
  because Gemma 2 has no QK-norm).
