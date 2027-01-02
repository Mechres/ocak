# Qwen4 (`qwen4exp`) support

Status: Vulkan executor (`qwen4_vk.rs`), CPU reference executor (`qwen4_exec.rs`) and a HIP one (`qwen4_hip.rs`, see [QWEN4-HIP.md](QWEN4-HIP.md)). Model: Qwen4-35B-A3B (40 layers,
2048 wide, 256 experts with 8 routed + 1 shared, 3B active). The GGUF comes from `ggml-org/Qwen4-35B-A3B-GGUF`
(`ocak pull ggml-org/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M.gguf`, 33.5 GiB; the machine needs the disk and
RAM or swap for the memory-mapped file, the 160M-row n-gram table is only touched sparsely).
Smaller files run faster on a 12 GB card: Unsloth's `unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ4_XS/` (29.8 GiB, recommended) and
`UD-IQ3_XXS/` (26.8 GiB, for 8 GB cards) are two-part GGUFs that load from their first part, with no change to the
executor (measurements in [COMPARISON.md](COMPARISON.md)). Unsloth's files carry their own MTP head (the `blk.40.*` tensors), which ocak
uses first; a separate head is only looked up (`OCAK_MTP_FROM`, else `mtp-<first part's file name>` next to the model) when the file has none.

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

## Vulkan executor

Everything runs on the GPU in one submit per token (only the n-gram row gather and embedding lookup are on the CPU;
the PLE layer itself is the `ple_gate`/`ple_conv` shaders plus a GPU history of the conv inputs, which the prefix snapshot
reads back): grouped RMS norm and the hyper-connection gate (new `hc_lo`, `hc_gate_mix`, `hc_combine`
shaders), DeltaNet (existing conv/step kernels, sigmoid-gated norm in `gated_rms_norm_sig`), gated attention
(`split_qg`, partial rotary, paged Q8 KV), router (`moe_topk_softmax`), shared expert and routed experts through the
indexed matvecs. The Q4_K_M experts are 18.7 GiB: 13 layers fit in VRAM, 27 sit in host-visible (GTT) memory that the
GPU reads over PCIe, so the whole model is GPU-resident on a 12 GB card with 16 GiB of GTT. Greedy output matches
llama.cpp ("The capital of France is" -> "Paris. The capital of Germany is Berlin. ..."). Decode is about 55-59 tok/s with GPU PLE, the fused grouped norms, a faster router top-k and a one-workgroup-per-row BF16 matvec for the hyper-connection `down`, on top of the per-layer VRAM expert caches (27 without them; hit rate about 78%) and the parallel PLE row gather (25-29 before)
(CPU reference: 2.6); the dense layers take about 35 ms per token, the rest is expert reads.

## Chat template

Qwen4's template looks like ChatML (`<|im_start|>`) but is not Qwen3's: every prompt starts with a
`<|im_start|>system\nReasoning effort is set to <effort>.<|im_end|>` turn (a user system message follows as a second
system turn), assistant history renders as `<think></think>` + content, generation starts after a bare `<think>`
(plus `</think>` for `off`), tools are declared by the template and tool results are `tool` turns. The built-in ChatML
renderer produced none of that, so `resolve_template` now selects the model's own Jinja template whenever it contains
`Reasoning effort is set to`. minijinja does not know HF's `{% generation %}` assistant-mask tags (they render nothing),
so they are rewritten to no-op statements before compiling. Rendered prompts were compared against llama.cpp's
`/apply-template` for 16 conversation/setting combinations (user, system + user, multi-turn, with default, thinking off,
`low` and `off`) and are identical. The tool dialect `Qwen4` keeps the Qwen XML output format but lets the template
render declarations, calls and results. A forced `tool_choice` prefill is skipped while the prompt is inside an open
`<think>` (the default).

Tokenization (pre-tokenizer `qwen4` = llama.cpp's `qwen35` regex with letters-and-marks) was compared against
`llama-tokenize` on 16 strings (English, Turkish, CJK, emoji, code, whitespace runs, special-token text): identical.

## Vision

The `mmproj-*.gguf` projector next to the model (`clip`, projector `qwen3vl_merger`, 27 blocks, no DeepStack taps,
2x2 merge to the model's 2048 width) is served by the existing Qwen3-VL encoder. The server picks the projector whose
`clip.vision.projection_dim` equals the model's embedding width (several Qwen-VL projectors can share a folder).
Image tokens replace the token embedding at their positions and carry multimodal RoPE triples `(t, h, w)`; text after
an image continues at `position + rope_delta` (`set_rope_delta`, as for Qwen3-VL). Full attention uses the
interleaved multimodal rotary (`rope_imrope_batch`) whenever a chunk contains image positions, the indexer rotates its
queries the same way and rotates each pooled block by the triple of its first member (the `idx_pool` shader reads a
per-position triple buffer), and the PLE n-gram hash sees the model's image stand-in token (`ple.image_token_id`) at
image positions. A hybrid executor holds one sequence and never reuses the page cache. A chat that contains
images, new ones included, resumes like one of text (from its end, its last-turn snapshot or host memory), but never
inside an image: the kept tokens are then the prompt's cache keys, whose image positions hold ids made from the picture's content,
and `prefill_with_images` sets `rope_delta` for the resume point from all images before it. The positions below that point
stay in the triple buffer. An image after that point is evaluated as in a full read. A full read itself keeps its batches, so
that its rounding does not change: its snapshot is the state at the last batch boundary before the final turn (`keep_linear_state`).

Memory: the Vulkan encoder allocates about 0.8 GB after the model loads. With less than about 1.5 GB of VRAM left it is
squeezed into spill memory and returns garbage embeddings, so the expert placement reserves 1 GB (plus the usual margin)
whenever a matching projector sits next to the model.

Vulkan encoder faults (fixed, root-caused with `RADV_DEBUG=hang` and per-block / per-op bisection):
- The FFN down projection has k = 4304, not a multiple of 32, so the batched matmul could not be used and `qmm`
  fell back to one matrix-vector dispatch per token: about 78,000 dispatches in one command buffer for a 2,900-patch image,
  which hung the GPU (garbage embeddings, then a lost device). Float weights whose width is not a multiple of 32 are now
  zero-padded at load (`ffn_up` gets zero rows and bias, `ffn_down` zero columns; the extra GELU outputs are exactly 0), and
  `qmm` warns once if the per-row fallback is ever taken for more than 64 rows.
- Attention cost grows with the square of the patch count; one submit for all 27 blocks of a 6,900-patch image ran past the
  driver's job timeout and the GPU was reset mid-flight. Images above 2,048 patches submit block by block.
The Vulkan encoder now matches the CPU one (worst relative error 1.5-1.7% at 2,880 and 6,912 patches; a 2,592-token image
encodes in about 5 s). Diagnostics: ignored tests `vulkan_encoder_matches_cpu_across_sizes` and
`vulkan_encoder_is_deterministic` in `vision.rs` (`OCAK_MMPROJ`, `OCAK_SIZES`, `OCAK_BLOCKS_LIST`, `OCAK_ENC_BLOCKS`) and the
`vk_vision_*` tests in `ocak-vk`.

## Sparse attention (indexer)

Each full-attention layer has an indexer (`blk.N.indexer.*`): a 128-wide key per position (`k_proj`), pooled over
blocks of 4 consecutive positions (mean, RMS norm, rotary on the first 64 dims at the block's first position), and a
4-head query (`q_proj`, RMS norm per head, rotary). A block is scored by `sum_h relu(q_h . k_block) / sqrt(128)`; a
token at position r sees only the complete blocks that end at or before r, keeps the best 512 of them, and attends
those 2048 positions plus its own incomplete block (the `(r + 1) % 4` positions ending at r, itself included). While
at most 512 blocks are visible (r < 2051) that is exactly dense attention, so short contexts are unaffected.
Vulkan: `idx_pool` pools newly completed blocks, `idx_topk` selects per token (binary search on the score bits, ties to
the lowest block), `attn_sparse` attends the selection; chunks that end before position 2051 keep the flash prefill
kernel. The raw and pooled key caches are kept current in every chunk so a context can grow past the threshold.

## Limits

- Prefill on Vulkan is batched (1024-token chunks; host-resident expert layers are copied into VRAM staging once per chunk and run through the grouped matmuls); the CPU executor is token by token (about 3 tok/s). The staging copies are about 45% of a 2K-token prefill when they run in line (each chunk moves all ~14 GiB of host experts over PCIe), so with a second compute queue they run on it, two layers ahead, into two alternating staging sets (`OCAK_QWEN4_STAGE_OVERLAP`): a submission boundary before each host layer's grouped matmuls waits for its copy (timeline semaphores), and the copy into a set waits for the matmuls two host layers back. The copy is a strided shader on 3 workgroups: at full PCIe rate the host reads slowed the main kernels as much as the overlap saved. RX 6700 XT, UD-IQ4_XS: 2K/8K/16K-token prefill 653/740/762 -> 841/990/1050 tok/s, output bit-identical.

- HIP runs contexts up to the indexer's `top_k` (about 2050 tokens) and falls back to Vulkan for longer ones.
- Sparse attention (indexer) is implemented on both executors; see the section above.
- MTP (in the model file or a separate `mtp-*.gguf`, Vulkan only) is on by default; see [Speculative decoding](#speculative-decoding).
- Prefix reuse (Vulkan): the engine keeps the DeltaNet conv/SSM states, PLE history and token history taken right before the last `<|im_start|>` turn of a request and resumes the next request from it when its prompt extends that prefix (chat turns re-render the final assistant turn, so the end of the previous prompt itself is not reusable). One snapshot is kept per conversation (`OCAK_LINEAR_SNAPS` keeps more for the live one), and up to `OCAK_PARK_SEQS` conversations are parked in host memory; KV for the prefix stays in the executor. A request that extends the whole previous sequence continues in place.
- Output near ties (a token pair within ~0.1 nat) can flip between kernel variants and against llama.cpp: the hyper-connection norm amplifies rounding, and batched, sequential and reference paths differ by up to ~0.5 nat in individual logits.
- `reasoning_effort` (`xhigh`, `high`, `low`, `off`; written into the template's system line) is accepted on `/v1/chat/completions` (top level or inside `chat_template_kwargs`) and passed to templates that read it; `off` also turns thinking off. An effort that the template refuses is left out: `medium` means `high` here, and with thinking off any effort is ignored. Anthropic requests keep `thinking: {type}` only.

## Concurrent requests (multi-slot)

Concurrent requests decode as one batch (`supports_hybrid_slots`, `forward_multi_slot`), as on the other hybrid
models. What differs is the storage: Qwen4's KV and indexer caches are per-layer contiguous buffers sized by the
capacity tier, not pages of the engine's pool, so a sequence's state is a whole `SeqSet`: the KV, raw and pooled
indexer keys of every full-attention layer, the DeltaNet conv/SSM states, the RoPE triples of its positions, the PLE
conv history and the CPU token history (the n-gram hash reads it). The working sequence's set lives in the layers;
each slot owns one, and `slot_state_save` / `slot_state_load` exchange buffer handles, so nothing is copied:

- A slot's prompt is evaluated through the working set as before; saving hands that set to the slot, and the fresh
  set the slot was allocated with becomes the working one. The request already running when slots start keeps the
  solo caches; the others start at `OCAK_QWEN4_SLOT_CAP0` (2048) tokens, about 100 MiB each, and grow in doublings
  as that sequence needs, without re-planning the experts (other sequences hold VRAM the plan does not know about),
  in GTT when VRAM is full. Shrinking waits until no slot holds a sequence.
- A multi-slot step records the layers once for all rows: projections, hyper-connection mixes, router, shared
  expert and routed experts run batched; the conv and DeltaNet step, PLE conv, RoPE, KV and indexer-key writes,
  block selection and attention run per row, at the row's position on its own set (rows are copied to per-row
  scratch where a kernel has no offset). Steps are bit-identical to solo decoding while every routed-expert layer
  is on the GPU (CPU-placed layers batch the rows and differ by rounding).
- Rows go in groups sized so the VRAM expert caches serve every step from VRAM: one lookup maps up to 128 routed
  ids (limited by the smallest cache's slot count), so 8 rows x 8 used experts run as one group when a host layer's
  cache holds at least 64 slots. With smaller caches the group shrinks (a group wider than the cache would read the
  host-resident layers uncached: 170 ms per step instead of 2 x 22 ms); without any cache it stays at 4 rows.

On the 12 GB RX 6700 XT (UD-IQ4_XS, 5 expert layers in VRAM), a decode step of 1 / 2 / 4 / 8 sequences takes 12.1 /
15.2 / 21.7 / 44 ms in the executor: 82 / 132 / 184 / 181 tok/s aggregate. Through the server (four 200-token chats,
prompt evaluation and sampling included), with the default `OCAK_HYBRID_SOLO`: 93-100 tok/s aggregate when they
arrive together, against 68 when they run one after another on the single-request path with MTP (before this, that
was also what concurrent requests got: they queued). With `OCAK_HYBRID_SOLO=0`: 104 tok/s together, 62 one after
another, i.e. a lone request on slots was about 10% slower than solo here (measured before slots could draft). With long prompts the gain shrinks to what
the decode share is worth: four 9.5k-token prompts took 56 s together and 58 s one after another (prompt evaluation
is most of it), and the caches of the later requests went to GTT once VRAM was down to 256 MiB free.

A lone text request on a slot drafts with the native MTP head (`OCAK_SLOTS_MTP`): with `OCAK_HYBRID_SOLO=0`, counting
went from 65 to 100 tok/s, a story stayed at 65 (few drafts accepted), and four chats together were unchanged. Drafting
stops for the rest of a request once another one is batched with it.

Limits: the slot path has no prompt lookup, so a lone request still runs solo by default (see `OCAK_HYBRID_SOLO`).
A finished slot is parked in host memory with its turn-start snapshot, as a solo conversation is, and the next turn resumes
from it on either path. A request that began in a slot can be a title or a summary beside a chat: it takes a free place or
that of a sequence no longer than itself, else it is not kept. So parking it does not evict a longer chat, but the place it
takes can make the next parking evict one.
With `OCAK_QWEN4_SLOT_PREFIX=1` instead, a finished slot's evaluated history and sequence state join the shared host/GTT
parked LRU (`OCAK_PARK_SEQS`). A sampled but unevaluated final token is excluded. Saving temporarily swaps in the
slot, then restores the working set even if copying fails. A later slot can consume the entry only if its prompt
strictly extends that entire history, not just a common system prefix. A new copy can temporarily use one extra
snapshot while the previous LRU victim is retained until copying succeeds. Requests are still admitted against
the engine's KV page pool (`--kv-pages`, twice the context by default) although Qwen4 keeps its own caches, so
several long requests at once can end early with `length` when that pool runs out. Image requests always run solo:
one that arrives while slots run waits for them to finish.

## CPU reference vs the GPU and llama.cpp

The CPU executor multiplies f32 activations by dequantized weights; llama.cpp and the Vulkan int8 matvecs quantize the
activations to Q8 first. On flat distributions this shifts log-probabilities by 0.05-0.4 nat (MoE routing amplifies it), so
greedy text can differ at near-ties ("The capital of France is Paris. The capital of" -> France on the CPU, Germany on
llama.cpp and Vulkan). Not a bug: Vulkan with `OCAK_QMV_INT8=0` (and `OCAK_QWEN4_NOBATCH=1`) reproduces the CPU
log-probabilities to within 0.03. `OCAK_QWEN4_TOP=1` prints the top log-probabilities (both executors) and the final hidden
state; `OCAK_QWEN4_LAYERS=N` stops both after N layers to compare hidden states.

## Speculative decoding

MTP is not byte-lossless on Qwen4: the verify step is a batched forward, which agrees with the one-token decode kernels only to
within kernel noise, so greedy text with MTP on can leave the MTP-off text at a near-tie (checked 2026-12-07 with
`OCAK_QMV_INT8=0` and the expert placement pinned: MTP off is byte-identical run to run; MTP on differed in 3 of 4 requests, a
poem and two image descriptions diverging after 80-170 characters, both readings coherent). Image requests behave like text
ones. `ci/mtp_lossless.sh` covers only the Qwen3.5-family RVN head, where verify and decode share kernels.

- **Verify and rollback (Vulkan).** `forward_verify_logits/argmax/2` run 2-4 tokens through the batched path with the
  per-row head (batched matmul, device argmax) and return each row's 4-stream residual. DeltaNet conv/SSM states are
  snapshotted after every verified token but the last by the existing `*_snap` kernels (`Ver::snaps`, allocated at the
  first verify); the PLE history is saved at the start of the chunk and rebuilt from the chunk's normalized vectors on
  rollback (`restore_recurrent_to`). KV and indexer entries of rejected positions are simply overwritten. The ignored test
  `verify_matches_sequential_and_rolls_back` checks that a verify chunk equals the plain batched forward and that a rollback
  leaves the exact state of a shorter batch. With this, prompt-lookup drafting (on by default) works for Qwen4: 74 vs 59
  tok/s on a repetitive list, output identical to plain greedy decoding.
- **MTP head** (`mtp-<model>.gguf` next to the model; on by default, `OCAK_QWEN4_MTP=0` or `OCAK_DISABLE_MTP` turns it off): one extra full-attention block with its own KV
  and indexer caches, fed by `eh_proj([enorm(e); hnorm(h_s)])` per stream; its experts are in host memory with a 48-slot
  cache. `h` is the main model's residual before the head mixer. The draft is the argmax of the head's own logits; chained
  drafts reuse the previous block output. The engine side is the existing MTP loop (the executor provides
  `native_mtp/mtp_draft/mtp_warm`). Acceptance is high (82% on prose in `mtp_draft_acceptance`, 96-98% on counting).
- **Copied passages.** From 8 matching tokens on, prompt lookup drafts 3 tokens instead of the head, which gets the passage's
  outputs in one batch before it drafts again (`mtp_due`, as on Qwen3.5 MoE). The head is hard to beat in regular text: in a
  list of numbered functions all its drafts were accepted, while a copy breaks off at every number. So `LookupGate` compares
  the time per token of both and asks for longer matches while copies lose.
- **Cost model and result.** The model is bound by routed-expert reads: every extra verified token brings its own 8
  experts and, with only ~40-55 cached experts per layer, more cache misses (a 2-token verify spends ~9 ms in
  `moe_cache_fill` against ~2 ms for a plain step). A 2-token verify costs about 1.5-1.7x a decode step, a 3-token one about
  2.5x, so one draft per step is the default (`OCAK_MTP_DRAFTS`). What made one draft pay: the wide BF16 matvec for the
  hyper-connection `down` for 2-4 tokens (`qmv_bf16_wg` with `batch`, 3.4 ms -> ~1 ms per verify) and integer-dot expert
  matvecs. Measured greedy / sampled (tok/s, mean of five chat prompts): 56.2 -> 60.1 / 57.6 -> 60.3, counting 66 -> 90,
  repeated list 60 -> 74, worst prose about -3%. Offline simulation of the routing traces: unique-expert grouping across
  the verify tokens would remove only ~25% of the expert reads (consecutive tokens share ~25% of their experts), a global
  LRU or an LFU policy only ~1 point of miss rate, so those were not built; expert-cache capacity matters most (+800 MiB of
  budget: +6% plain decode, more for verify).

## Submit overlap and the PLE gather

Decode-sized steps put their per-token inputs (residual, PLE embeddings, RoPE triples) into the command buffer with
`Recorder::update` and call `Recorder::split` after layer 10: the first part is submitted without waiting (a second command
buffer and fence alternate; the new part starts with a full barrier) while the CPU records the remaining layers. Together:
+8% plain decode, same text. The remaining CPU-serial cost is the n-gram row gather (41 us to 5 ms per token): the 12.8 GB
table does not fit the page cache next to the model on a 32 GB machine, so unseen n-grams are random disk reads. A row cache
would not help (about 15% of rows repeat across generations), and the rows depend on the token that was just sampled, so the
gather cannot start earlier.

## Disk-cached MoE (`Place::DiskCached`)

When opted in on a discrete GPU (`OCAK_EXPERT_DISK_CACHE=auto` when VRAM plus host-visible GTT — capped at ~50% of
physical RAM on Windows WDDM — cannot fit all 40 routed-expert layers without spilling to `Place::Cpu`, or
`OCAK_EXPERT_DISK_CACHE=1` to force it for all non-resident layers; disabled by default and on APUs),
`PlanInputs::plan` selects `Place::DiskCached(slots)`:

- **3-tier hierarchy (0 MiB GTT, 0 CPU layers).** Every layer gets an L1 VRAM LRU `ExpertCache`, backed by
  `DiskExpertStore` (`crates/ocak-engine/src/disk_expert_store.rs`): an elastic L2 RAM LRU pool with second-chance
  admission (`seen >= 2`, keeping one-shot experts from evicting warm ones) and L3 direct shard-file reads
  (`GgufFile::tensor_file_location` + `seek_read`/`pread` across up to 4 threads, bypassing `mmap` page faults).
- **Elastic L2 RAM & L1 VRAM safety margins.** By default (`OCAK_EXPERT_RAM_MB=auto`), L2 is backed by ~128 MiB OS
  chunks (`VirtualAlloc`/`VirtualFree` on Windows, `mmap`/`munmap` on Unix) that grow lazily from `256 MiB` up to
  `3072 MiB` while free host RAM exceeds the `3072 MiB` reserve + 512 MiB hysteresis, and shrink immediately under
  memory pressure (relocating surviving hot entries out of the dropped tail chunk so physical pages return to the OS).
  L1 VRAM similarly shrinks under external GPU pressure (`free < 384 MiB` reserve) and regrows at request boundaries or
  while `ocakd` is idle (`Executor::adapt_memory_pressure`). `grow()` preserves `DiskCached` down to `min_slots` instead
  of falling back to `cache_off`.
- **On-demand prefill staging, async `NO_BUFFERING` NVMe prefill & `pb_lend = 2048`.** In pure `DiskCached` mode, the
  ~312 MiB `stage` buffers are allocated only during streamed prefills (`bt >= 64`) and released back to L1 expert
  caches for decode (+7 L1 slots/layer on 8 GiB VRAM). For batched prefills, `PrefillPrefetcher`
  streams layer `i + 1` over a dedicated sequential `FILE_FLAG_NO_BUFFERING` / `O_DIRECT` handle into 1 or 2
  persistently mapped `SharedBuffer`s while the GPU computes layer `i` via `qmm_grouped`, paired with `pb_lend = 2048`
  (borrowing 416 MiB from unused L1 caches on prompts > 1024 tokens and restoring them before decode). On an 8 GB
  RX 6700S + 16 GB RAM Windows laptop (`GSQ-RCO-IQ3_S`, Micron 2450 NVMe at 3.04 GiB/s), this moves prefill from ~90 to
  301–328 tok/s, cuts load time from 38.8 s to ~2.5 s, halves RAM Working Set (~3.9–4.8 GiB vs 8.5+ GiB WDDM OOM),
  and supports dynamic KV growth up to 64K–128K tokens.
