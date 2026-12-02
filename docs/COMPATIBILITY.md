# Architecture compatibility sweep (2026-12-02)

Small Q4_K_M GGUFs, greedy decoding, prompt `The three laws of thermodynamics are`, Ocak on Vulkan
(RX 6700 XT) against `llama-completion` from a local llama.cpp build.

| Model | GGUF architecture | Result |
| :--- | :--- | :--- |
| Llama-3.2-1B-Instruct | `llama` | runs; text identical to llama.cpp for 40 tokens (after the BOS fix below) |
| LFM2.5-2.6B | `lfm2` | runs; diverges from llama.cpp at a floating-point near-tie (Ocak CPU = llama.cpp GPU, Ocak Vulkan = llama.cpp CPU) |
| OLMo-2-0425-1B-Instruct | `olmo2` | not supported |
| Granite-3.3-2B-Instruct | `granite` | not supported |
| Gemma-2-2B-it | `gemma2` | not supported |
| SmolLM3-3B | `smollm3` | not supported |
| Phi-3.5-mini-instruct | `phi3` | not supported |
| OLMoE-1B-7B-0125-Instruct | `olmoe` | not supported |

Unsupported architectures fail at load with a clear message naming the architecture; none loaded
wrongly. They can still be served through the llama-server bridge.

## Found and fixed
- **BOS default for llama3-style BPE vocabs.** llama.cpp prepends BOS by default for `llama3`, `llama-bpe`,
  `lfm2`, `falcon3`, `pixtral` and similar vocabs when the GGUF has no `tokenizer.ggml.add_bos_token`
  key (Llama 3.x files usually omit it). Ocak only defaulted it on for SPM, so raw completions and the
  built-in Llama-3 chat layout (which does not emit BOS in text) went out without `<|begin_of_text|>`.
  Now matches llama.cpp.

## Likely next architectures, by reuse
- Dense, near the existing path: `phi3` (fused QKV and gate/up tensors), `gemma2` (soft-capping, sliding
  window), `olmo2` (post-norm placement, QK-norm), `granite` (scaling multipliers), `smollm3` (NoPE layers).
- MoE on the `qwen3moe` router path: `olmoe`, Mixtral/Qwen2-MoE variants.
- Larger: gpt-oss (MXFP4, attention sinks), DeepSeek-V2 (MLA exists for Xing).
