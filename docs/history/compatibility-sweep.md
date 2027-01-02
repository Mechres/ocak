# Architecture compatibility sweep (2026-12-02)

A record of one test day, with later additions. [MODELS.md](../MODELS.md) lists what is supported today.

Small Q4_K_M GGUFs, greedy decoding, prompt `The three laws of thermodynamics are`, Ocak on Vulkan
(RX 6700 XT) against `llama-completion` from a local llama.cpp build.

| Model | GGUF architecture | Result |
| :--- | :--- | :--- |
| Llama-3.2-1B-Instruct | `llama` | runs; text identical to llama.cpp for 40 tokens (after the BOS fix below) |
| LFM2.5-2.6B | `lfm2` | runs; diverges from llama.cpp at a floating-point near-tie (Ocak CPU = llama.cpp GPU, Ocak Vulkan = llama.cpp CPU) |
| OLMo-2-0425-1B-Instruct | `olmo2` | **supported on Vulkan, HIP and CPU** (HIP added later; originally added after the sweep): Vulkan matches llama.cpp exactly on 3 of 4 prompts (the fourth shares 134 chars); 326 tok/s decode on the RX 6700 XT vs 7.5 on CPU |
| Granite-3.3-2B-Instruct | `granite` | **supported on Vulkan, HIP and CPU** (added after the sweep, tested with Granite 4.2 3B / 8B / 30B, 4.1 3B / 30B, 4.0 Micro / 350M and 3.1 1B-A400M / 3B-A800M): next-token distributions within 0.03 KL of llama.cpp on Q4_K_M, the usual distance between two backends |
| Gemma-2-2B-it | `gemma2` | **supported on Vulkan, HIP and CPU** (HIP added later; originally added after the sweep): Vulkan equals the CPU reference on 2 of 3 prompts (the third drifts after 76 chars, plausibly Q8-KV rounding); the CPU run equals llama.cpp's CPU run on the first prompt while llama.cpp's own GPU and CPU runs disagree on two prompts (near-ties). 155 tok/s decode on the RX 6700 XT vs 3.6 on CPU |
| SmolLM3-3B | `smollm3` | **supported on Vulkan, HIP and CPU** (added after the sweep): the most likely next token equals llama.cpp's at 29-32 of 32 positions, within 0.02 KL |
| Phi-3.5-mini-instruct | `phi3` | **supported** (added after the sweep): identical to llama.cpp for 3 of 4 short prompts and for 40 tokens with the long-context factors; one prompt diverges after a long shared prefix |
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
- MoE on the `qwen3moe` router path: `olmoe`, Mixtral/Qwen2-MoE variants.

## phi3 notes
- Fused `attn_qkv` and `ffn_up` (gate rows then up rows) are exposed as separate row-range views at GGUF open,
  so the llama code path is reused unchanged.
- LongRoPE: `rope_factors_short` is published as `rope_freqs.weight`; contexts above
  `original_context_length` (4096) switch to `rope_factors_long`, as llama.cpp does. The attention factor
  (`rope.scaling.attn_factor`, 1.19 for Phi-3.5) scales cos/sin and rides in-band as one extra element at
  the end of the RoPE factor table (all `rope_ext` kernels read it; 1.0 for other models, bit-identical
  outputs verified on LFM3 and Gemma 3 across Vulkan, HIP and CPU).
- `<|end|>` is an end-of-generation token, as in llama.cpp, except on gpt-oss, where it only closes a channel.

## olmo2 and gemma2 notes
- Both run on Vulkan, HIP and CPU. On Vulkan, Gemma 2's attention soft-cap is a
  push constant of the plain and split attention shaders (`Recorder::set_attn_softcap`) and of the
  prefill one (`attention_prefill.comp`). On HIP, `attn_softcap` is passed to all attention kernels (`attention_split_f16_*`, `attention_prefill_f16`, `attention_f16`, and `attention_slots_f16`).
- OLMo 2: no pre-attention / pre-FFN norm (`ModelConfig::pre_norms`), QK-norm over the whole projection
  (weight length `n_head * head_dim`), post-attention and post-FFN norms. Tokenizer pre-type `dbrx` uses the
  llama3 split regex.
- Gemma 2: attention-logit soft-cap (`cap * tanh(score / cap)`, 50.0) inside attention, final-logit soft-cap 30.0,
  local/global layers alternating (local first), no QK-norm. The 27B variant (46 layers) needs
  `query_pre_attn_scalar` folded into the attention scale, which cannot be folded without QK-norm: it is rejected.
