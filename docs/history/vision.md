# Vision (Qwen3-VL) plan

Status: done, kept as the record of how image input was built. The sections up to "Order of work" describe the plan as
it was written, not today's code. Since then Gemma 3 / 4, Qwen4, the Qwen3.5 family, Muse Glimmer and Inkling-2-Mini / Neutrino-2 were added;
[MODELS.md](../MODELS.md) and [SERVER.md](../SERVER.md) say what works where.

## What already exists (reuse)

- `audio/qwen3.rs` is the template: an `mmproj` GGUF is loaded by an encoder, the encoder output (`Vec<Vec<f32>>`, one
  `[n_embd]` per position) is fed to the decoder through `Executor::forward_embd` between prefix and suffix tokens
  (`NativeEngine::generate_multimodal_greedy`). Both Vulkan and HIP executors implement `forward_embd`.
- `qwen3vl` is already a supported decoder architecture (ASR uses it), `catalog.rs` already flags `mmproj-*` files,
  and `ensure_asr` shows how the server loads and budgets a second GGUF.

## What was missing

1. **DeepStack.** `config.rs` rejects `qwen3vl` with `n_deepstack_layers > 0`, which is what Qwen3-VL has. Visual
   features from several ViT layers are added to the hidden state of the first N decoder layers at the image
   token positions. Needs a per-position "extra add" input in both executors' layer loops (after layers 0..N-1).
2. **M-RoPE.** Image tokens need 3-component position ids (t, h, w) with the interleaved section layout from
   `rope.dimension_sections`; text tokens use t=h=w. Needs a position-id vector per token in the RoPE kernels
   (Vulkan + HIP + CPU) instead of one scalar `pos`, and the KV position bookkeeping after an image (next text
   position = max position used + 1, not the token count).
3. **Vision encoder** (new `vision.rs`): ViT with patch embedding (conv 16x16 as matmul, plus temporal dim 2),
   learned + 2D-rope position embeddings, 24-27 blocks with LayerNorm/GELU MLP, patch merger (2x2 -> 1) and the
   DeepStack mergers. Run on CPU first (like `Qwen3AEncoder`), Vulkan later if it is the bottleneck.
4. **Image pipeline**: decode base64 `data:` URLs / http(s) (PNG, JPEG via the `image` crate or a minimal decoder),
   smart-resize to multiples of 32 within min/max pixel limits, normalise, patchify.
5. **Prompt/engine integration**: chat template emits `<|vision_start|><|image_pad|>...<|vision_end|>`; the pad
   run is replaced by N embeddings. The current engine API takes a token list only, so it needs a prompt made of
   segments (tokens | embeddings) with real sampling, KV radix cache keys that include an image hash, streaming,
   logprobs and batching - `generate_multimodal_greedy` is greedy and single request only.
6. **Server**: parse `image_url` (OpenAI) / `image` (Anthropic) parts, locate `mmproj-*` next to the model,
   memory accounting for the encoder, `/v1/models` capability flag, remove the 400.

## Model facts (Qwen3-VL-2B, read from the GGUF headers)

- Decoder `qwen3vl`: 28 layers, n_embd 2048, 16 heads / 8 KV heads, head 128, `rope.freq_base` 5e6,
  `rope.dimension_sections` [24, 20, 20, 0] (sums to head_dim/2 = 64), `n_deepstack_layers` 3 (added to the
  hidden state after decoder layers 0, 1, 2 at the image-token positions).
- Vision tower (`clip`, projector `qwen3vl_merger`): 24 blocks, width 1024, 16 heads, FFN 4096 (GELU), fused
  `attn_qkv`, LayerNorm eps 1e-6, patch 16, `spatial_merge_size` 2, image mean/std 0.5/0.5. Patch embedding is two
  conv kernels (`v.patch_embd.weight` and `.weight.1`, the two temporal slices; a still image repeats the frame).
  Learned position table `v.position_embd.weight` is 48x48 (2304) and is interpolated to the image grid; blocks
  also use 2D rotary positions (to confirm against `clip.cpp`).
- Outputs: `v.post_ln` then merger `mm.0` (4096 -> 4096) + GELU + `mm.2` (4096 -> 2048) for the final embeddings;
  DeepStack taps after ViT blocks 5, 11, 17 (`v.deepstack.N.{norm,fc1,fc2}`, each also 4096 -> 2048), giving three
  extra `[n_tokens, 2048]` tensors per image.
- Cost: a 448x448 image is 28x28 patches = 196 merged tokens; limits on image size decide prefill cost.

## Order of work (each step testable alone)

1. Model (downloaded to `~/models/qwen3-vl-2b/`): `Qwen3VL-2B-Instruct-Q4_K_M.gguf` (decoder) plus
   `mmproj-Qwen3VL-2B-Instruct-F16.gguf` (accuracy reference) and `-Q8_0.gguf` (smaller, same loader path as the
   ASR mmproj). 2B first, 4B/8B after.
2. Encoder on CPU, checked against llama.cpp `mtmd` embeddings for the same image (cosine > 0.999 per token).
   Reference tooling is built at `~/llama.cpp/build/bin`: `llama-mtmd-debug -p encode --image <white|cb|rainbow|...>
   -n <edge>` dumps encoder output for synthetic square images (no image decoding needed for the first
   comparison; `-p preproc` checks the resize/normalise step), and `llama-mtmd-cli` gives end-to-end answers
   for the final check.
3. M-RoPE position ids in the CPU reference path, then Vulkan, then HIP. Test: text-only output unchanged
   (t=h=w must reproduce plain RoPE bit-for-bit).
4. DeepStack add in the executors. Test: logits for a fixed image prompt vs llama.cpp.
5. Segment-based prompt in `GenRequest` + sampling/stop/logprobs reuse; radix cache key with image hash.
6. Server wiring, then `ocak chat --image`, docs, CI test that skips without the model.

## Progress

- **Step 2 done** (`crates/ocak-engine/src/vision.rs`, CPU encoder + `examples/vision_debug.rs`): the encoder's
  main embeddings and three DeepStack taps match `llama-mtmd-debug` (F16 mmproj) on gray / checkerboard /
  rainbow images of 64, 96 and 224 px to 0.01-0.06 % of the total checksum (the residual is llama.cpp's F16
  compute), including the position-table interpolation and the 2D vision RoPE. `matches_llamacpp_checksums`
  pins two of those values. Confirmed details: still image = both temporal kernels summed, tokens in
  2x2-merge-window order, GELU is the tanh form, rotary pair j rotates (j, j+32) with the row position for j < 16
  and the column position otherwise, theta base 10000.
- **Steps 3-4 done on the CPU executor**: `ops::rope_imrope` (interleaved sections [24, 20, 20, 0], image tokens
  use ids (t, h, w) = (p, p + row, p + col) and e = 0, text uses one id for all four so it stays plain RoPE),
  DeepStack additions after decoder layers 0..2, `Executor::{forward_image_embd, set_rope_delta}` (default:
  unsupported), `ModelConfig::{n_deepstack, rope_sections}` (the deepstack rejection is gone; the VL decoder now
  also loads as a text-only model on every backend), and `NativeEngine::generate_image_greedy` (next text
  position is p + max(rows, cols), so the KV slot and the RoPE position differ by a delta).
  `examples/vision_chat.rs` answers questions about a PPM image; greedy output is identical to
  `llama-mtmd-cli` for two different questions on a synthetic 224x224 image (Q4_K_M decoder, F16 mmproj).
  Decoder on CPU: ~13 s for 49 image tokens + 40 tokens of text; the encoder takes 8.6 s for those 49 tokens.
- **Step 5-6 done for the CPU path** (`generate()` + server): image markers (`<|vision_start|><|image_pad|><|vision_end|>`) in
  the prompt expand to one KV slot per patch; prefill runs text spans through `forward_batch` and patches with
  their (t, h, w) ids and DeepStack features; the rope offset is reset after every image request. The server
  accepts base64 PNG/JPEG on the OpenAI and Anthropic endpoints (`--native-vision`), decodes with the `image`
  crate (the only new dependencies besides `base64`; the engine crate stays free of decoders), preprocesses like
  llama.cpp (verified: same greedy answer for a 300x200 image) and caps image size with `--vision-max-tokens`.
  Message text is fenced against special tokens, so the server writes a private-use placeholder for an image
  and splices the real markers into the rendered prompt outside the fence; forged placeholders or literal
  `<|image_pad|>` in text make the marker count differ from the image count and get a 400.
  Not done: prefix-cache reuse for image requests, batching, remote image URLs.
- **Vulkan executor done**: new `rope_imrope.comp` (single-token interleaved M-RoPE), `Recorder::rope_imrope`,
  DeepStack added to the layer output in `forward_inner` (`o += ds[li]` before the fused add + norm), RoPE
  position = KV slot + `rope_delta` in the single-token and batched paths (slot batching is skipped while a
  delta is active). Greedy output on the 300x200 test image is identical to the CPU path and llama.cpp; the
  decode of the image request dropped from 12.7 s (CPU) to 0.3 s. The server loads vision models on Vulkan
  (HIP fell back to Vulkan at that point), keeps `--native-vision` on by default and caches encoder outputs per image.
- **GPU encoder done** (`vision_vk.rs`, shaders layernorm_rows / bias_act / rope_vision / attention_bidir,
  matmuls through the existing `qmm`): patch embedding stays on the CPU, everything else runs on Vulkan, cosine
  > 0.9995 against the CPU encoder on every output (main + 3 taps). 448 px: 0.17 s (CPU 3.5 s), 768 px: 0.7 s,
  1024 px (1024 tokens): 1.8 s. The first attention kernel (a thread per key, strided loads) took 2 s at 768 px
  and then lost the device; the replacement is a flash-style kernel (16 queries x 64-key tiles in shared memory,
  online softmax; head_dim 64). `VisionEncoder::load(path, gpu)` picks Vulkan and falls back to the CPU encoder.
- **Prefix cache for image requests**: the radix keys replace the pad tokens by ids derived from the image
  content hash (`VisionEmbeds::key`), so identical pictures share KV pages and different ones never do; a hit can
  start in the middle of an image (patches are independent given the cached prefix). Server test checks that a
  repeated request answers identically and that another picture under the same text does not hit.
- **Batched image prefill on Vulkan**: `Executor::forward_image_batch` (default: one patch at a time) is
  implemented through the normal batched prefill path (`forward_batch_chunk`): embeddings are uploaded into the
  activation buffer instead of embedded from tokens, `rope_imrope_batch.comp` takes per-token (t, h, w) ids and
  DeepStack features are folded into the layer output like in the single-token path. 484 image tokens now
  prefill in well under a second (decode step of the request: 0.2 s total, was ~4 ms per patch).
- **Other sizes verified against llama.cpp** (greedy, `llama-mtmd-cli`): Qwen3-VL-2B (54 and 484 image
  tokens), 4B and 8B all give identical text. The 8B vision tower is 1152 wide with 72-wide heads and a 4304-wide
  FFN; the attention shader is compiled per head width (`attention_bidir_64` / `_72`, a compile-time constant keeps
  the accumulators in registers and was faster than the runtime-width version), the 8B encoder takes 0.43 s for
  196 tokens on the GPU (CPU 5 s) and matches the CPU encoder (cosine > 0.9995; the test covers 2B and 8B).
- **Encoder speed (CPU)**: a batched matmul (each weight row dequantised once and used for all tokens, AVX2 dot)
  took 448x448 (196 tokens) from 36 s to 3.5 s on the CPU with unchanged checksums. The decoder prefill of the
  image tokens (one token at a time through `forward_image_embd`) is now the larger CPU cost.
- llama.cpp's `build/bin` mixed binaries from two builds (segfault); `llama-mtmd-debug` / `llama-mtmd-cli` were
  rebuilt in place (`cmake --build build --target llama-mtmd-debug llama-mtmd-cli`).

- **HIP decoder done**: `step_meta` grew a third word (`rope_delta`) that the meta RoPE kernels add to the KV
  position, so graph decode, verify and the batched prefill need no re-capture; images go through the
  non-graph batched prefill (`forward_image_batch`: embeddings uploaded into `x`, new `rope_imrope_batch_f32`
  kernel, DeepStack rows added to the FFN output of layers 0..2). Multi-slot decode returns None while a delta is
  active; models with rope factors or hybrid layers reject a delta. The server test runs on HIP too (skipped
  without ROCm); 2B/4B/8B describe the test pictures correctly (HIP and Vulkan differ in greedy wording on text
  alone as well, since HIP quantizes activations).

- **Slots and speculation done**: `ActiveSlot` carries its `rope_delta` and radix `cache_keys`; `SlotStep.rope_delta`
  feeds the per-slot RoPE position in the Vulkan multi-slot path and a `slot_delta` buffer in the HIP kernel
  `rope_slots_f32`. `generate` and `open_slot` reset the executor's delta first. Test
  `image_slots_match_single_path` (2 images + a text request in slots vs the single path with lookup drafting,
  Vulkan and HIP) passes.

## Gemma 3 / Gemma 4 (added 2026-12-05)

- **Projectors** (`vision_gemma.rs`, CPU reference, mirroring llama.cpp `models/{gemma4v,gemma4uv,siglip}.cpp`):
  `gemma4v` (Gemma 4 E2B / E4B: 16-block ViT, RMS norms, per-head Q/K norms, weightless V norm, NeoX 2D RoPE with
  theta 100 on each half of a head, attention scale 1, GELU-gated FFN, clamped linears, 3x3 average pool, scale
  sqrt(width)); `gemma4uv` (Gemma 4 12B: no transformer, 48x48 patches LayerNorm'd / projected / LayerNorm'd, x and
  y position rows, LayerNorm); `gemma3` (SigLIP at 896x896, 4x4 pool to 256 tokens, RMS norm times `soft_emb_norm`,
  transposed input projection). Checksums match the current upstream `llama-mtmd-debug` (CPU) to 0.005-0.03 %;
  the older `~/llama.cpp` build still used GELU-quick and bilinear resizing for Gemma 4 and is not a valid reference.
- **GPU encoder** (`vision_gemma_vk.rs`): the transformer blocks on Vulkan with the existing ViT kernels plus
  `clamp.comp`, `rope_vision_g4.comp` and planar Q/K/V addressing in `attention_bidir.comp`; cosine 0.999999 against
  the CPU encoder. Gemma 3: 2.1 s per image (CPU 55 s); Gemma 4 E4B: 0.05 s for 42 tokens.
- **Decoder**: image tokens take plain RoPE positions (`ModelConfig::image_linear_positions`, no offset after an
  image, also in the slot path). On Gemma 3 and Gemma 4 except E2B / E4B (`image_bidirectional`) the tokens of one
  image see each other in both directions: `vis_end` in `attention_prefill.comp` / `attention.comp` (Vulkan) and
  `attention_prefill_f16` (HIP); the image is one prefill batch, capped at 256 tokens. Embeddings are not scaled by
  sqrt(n_embd) (text tokens are); Gemma 4 per-layer inputs of image rows use token 0's row. Markers follow llama.cpp:
  `<|image>` + pads (`<|image|>`) + `<image|>`, `<start_of_image>` + pads (`<image_soft_token>`) + `<end_of_image>`.
- **Verified** against upstream `llama-server` (same image, greedy, first-token log-probs): Gemma 4 E4B within 0.04
  nat; Gemma 4 12B within 0.01-0.2 nat with float activations (`OCAK_MMQ=0 OCAK_QMV_INT8=0`; int8 activations move
  it by up to ~0.5), Gemma 3 4B within 0.6 nat on square pictures. Without the bidirectional mask the 12B describes
  shapes in the wrong place. Vulkan and HIP, single and slot paths give the same text.

## Muse Glimmer and Inkling-2-Mini / Neutrino-2 (December 2026)

One encoder (`vision_muse.rs`, `vision_muse_vk.rs`) serves both. Inkling-2's adds a class token and a scale per channel,
attends over the whole image in every block and pads pictures instead of resizing them; its image tokens skip the token
norm, and each picture is a message of its own in the prompt. Its embeddings match `llama-mtmd-debug` to about 0.001 per value,
the Vulkan encoder matches the CPU one (cosine 1.000000), and Inkling-2-Mini describes the test pictures as `llama-server` does.
