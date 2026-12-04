# Qwen4 (`qwen4exp`) support

Status: CPU reference executor (`crates/ocak-engine/src/qwen4_exec.rs`). Model: Qwen4-35B-A3B (40 layers,
2048 wide, 256 experts with 8 routed + 1 shared, 3B active). The GGUF comes from `ggml-org/Qwen4-35B-A3B-GGUF`
(`ocak pull ggml-org/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M.gguf`, 33.5 GiB; the machine needs the disk and
RAM or swap for the memory-mapped file, the 160M-row n-gram table is only touched sparsely).

## Architecture (transcribed from llama.cpp `src/models/qwen4exp.cpp`)

- **Hyper-connections.** The residual is 4 parallel streams (`[4, 2048]`). Before the token mixer and before the
  MoE a grouped RMS norm (one norm per stream, weights pre-folded to `1 + w`), a low-rank gate (`down_inject`
  8192 -> 256 + 4, silu, `up` 256 -> 8192) and a mean over the sigmoid-gated streams produce the block input; the
  4 extra outputs ("inject") scale the block output back into each stream (`2 * sigmoid(inject)`). The final
  mixer (`output_hc_*`) replaces the output norm.
- **Token mixers.** Layers 0-2 of each group of 4 are gated DeltaNet (same recurrence as Qwen3.5, but the
  gated norm uses a sigmoid gate instead of silu); every 4th is full attention (16 heads, 2 KV heads, head 256,
  `q|gate` interleaved per head, QK norm, partial rotary of 64 with theta 1e7, sigmoid output gate).
- **MoE.** Softmax router over 256 experts, top 8, weights renormalised; plus a shared expert scaled by
  `sigmoid(ffn_gate_inp_shexp . x)`.
- **n-gram PLE.** Before layer 1: for each token, 16 rows of a 160M x 128 table are gathered by hashing the last
  2 and 3 tokens (`mixed = (t0*m0) ^ (t1*m1) ^ ...`, `row = mixed % vocab[h] + offset[h]`, an EOS cuts the
  window), projected to a per-stream key and a value, gated by a signed-sqrt dot product against the residual,
  normalised, and mixed with a dilated (3) depthwise causal conv with a 9-token history.

## Verification

Against llama.cpp built from source on the same GGUF: layers 0-2 (DeltaNet) match to 0.6% relative error
(quantised-activation noise), and teacher-forcing the reference's 80-token greedy continuation gives the same
top-1 token at 78 of 79 positions. The chat template, reasoning split and tool dialect (Qwen XML) work through
the server.

## Limits

- CPU only (about 2.5 tok/s decode, sequential prefill); `--backend vk|hip` falls back to CPU.
- Attention is dense. The model's sparse-attention indexer (top 2048 tokens by pooled-key score) only changes the
  result past 2048 tokens of context; the executor warns there and stays dense.
- No MTP (the separate `mtp-*.gguf` is not used), no vision, no prefix reuse between requests.
- `reasoning_effort` levels (`low`/`xhigh`) are not plumbed to the template; `enable_thinking` true/false works.
