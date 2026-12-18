# Performance notes

Working log of GPU performance work on ocak (RX 6700 XT / RDNA2, Mesa RADV). It records what was
measured, what helped, and — just as important — what was tried and **did not** help, so the same
experiments are not repeated. Keep it up to date when you try something new: add a line under
"Tried and rejected" even (especially) when an idea fails.

## How to measure

- **HIP runs: check the backend.** A `--backend hip` request loads on Vulkan when the file plus 1.5 GiB does not
  fit in free VRAM, and a finished process's VRAM is returned with a delay, so back-to-back runs of a large model
  can alternate HIP / Vulkan. Check the `Loaded ... on HIP` line (`ci/mtp_lossless.sh` and `count-test` do).
- **Per-kernel GPU time:** `OCAK_GPU_PROFILE=1 ocak run ...` or `... ocak bench ...` prints a
  table of pipelines by total GPU time (dispatches are serialized for timing, so per-call numbers
  are exact but the total can exceed wall time when work normally overlaps).
- **End-to-end:** `ocak bench --prompt-tokens 512 --decode-tokens 64` (prefill / decode tok/s per
  model), or `ocak run --model M --prompt P --max-tokens 128 --temp 0` (prints prompt / decode
  tok/s). Run twice: the GPU's clock / thermal state moves results by ~5-10% between runs.
- **Never benchmark while anything else uses the GPU** (games, video, another `ocak` / llama.cpp
  run): both measurements become garbage. The GPU checks are local now (`ci/gpu_check.sh`,
  `--bench` adds the baseline comparison; the self-hosted GPU CI was dropped on 2026-11-30).
- **Per-shape GPU time:** `OCAK_GPU_PROFILE=grid` keys the table by pipeline *and* workgroup
  grid, which separates the matmul shapes (q/k/v/o/gate/up/down) behind one pipeline name.
  Compare with llama.cpp's per-op table: `GGML_VK_PERF_LOGGER=1 llama-bench -p 512 -n 0 -r 1`
  (~/llama.cpp-xing/build-vulkan/bin).
- **Shader statistics / ISA:** `MESA_SHADER_CACHE_DISABLE=true RADV_DEBUG=shaders,shaderstats`
  (VGPRs, "Subgroups per SIMD" = occupancy, instruction counts, full disassembly). Counting the
  instructions in a hot loop explained more than any amount of guessing (see "decode is
  instruction-bound" below).
- **Micro-benchmarks:** `cargo test --release -p ocak-vk vk_qmm_tiled_bench -- --ignored --nocapture`
  (2560x9216x256 matmul per format), `vk_qmm_grouped_bench`, `vk_small_batch_bench` (decode
  matvec at Qwen3.8's FFN shape, rotating 6 weight copies). A single small weight matrix stays in
  the 96 MB Infinity Cache across repeats and reports impossible bandwidth — rotate buffers that
  together exceed ~100 MB.
- **Comparing sampled runs:** `SamplerParams::seed = 0` means a random seed per run; set
  `OCAK_SEED=<n>` to fix it. With a fixed seed, sampled output must be identical with MTP on and off.
- **MTP must stay lossless:** with greedy sampling, `OCAK_DISABLE_MTP=1` and the default must
  produce identical text. The verify step (`forward_verify2`, batched layer code) and single-token
  decode use different call paths, so every kernel pair must give bit-identical results: same
  matvec kernel for 1 and 2..8 tokens, same reduction order in `add_rms_norm` and `rms_norm`.
  `vk_matvec_batch_matches_single_bitwise` checks the matvecs; check the end-to-end equality
  after touching norms, matvec routing or anything in the decode path.
- **Correctness bar for kernel changes:** `cargo test --release --workspace` (GPU kernels vs
  reference kernels / CPU), `ocak count-test` (long-context counting, 8 models), greedy output
  vs the previous build on a fixed prompt, and for numerics changes `ocak parity-test` (logit
  cosine vs libllama). int8 activations make greedy output differ in wording on some models;
  that is expected — check coherence and parity cosine, not bit equality.

## Current design (what is fast and why)

### Prefill (batched)
- **int8 dot-product matmul** (`qmm_q8.comp`): activations quantized to int8 blocks of 32
  (`quant_q8.comp`, reused across matmuls on the same input), weights unpacked to int8
  (`dequant_i8.glsl`), `dotPacked4x8EXT`. ~1.8x the fp16-tile kernel. Instruction-issue bound:
  ~620 instructions per 32-wide K block, 256 of them dot4, ~128 the float scale fix-up.
- Scales live in **scalar shared arrays**; formats without a block min skip the min term.
- **Split-K** (`sum_splits.comp`) whenever the grid has < 40-80 workgroups (small-m matrices
  like 24/48-row projections or 1024-row KV projections).
- **Grouped (MoE) int8** with 64-column tiles; MoE prefill chunks sized to give experts many
  tokens per weight pass (Inkling: 512-2048 tokens chosen from free VRAM; Xing 1024).
- **Flash-style attention** (`attention_prefill.comp`, `inkling_attn_prefill.comp`,
  `mla_attn_prefill.comp`): K/V tiles staged once per workgroup for many query rows,
  **padded shared rows** (64-word rows put every lane on one bank), register prefetch of the next
  tile, 2 query rows per thread; QK uses `OpFDot2MixAcc32VALVE` (fp16 dot, fp32 accumulate) when
  `VK_VALVE_shader_mixed_float_dot_product` is available, and so does P x V, with V staged as key pairs per
  output dim (one dot per two keys instead of an unpack and two FMAs per key: +6-8% kernel, Qwen3-4B 16k-token
  prefill +4.7%). head_dim 256 keeps the query rows in registers (8 lanes per row pair, partial dots summed
  across them) and softmax / P too: the Q tile and P rows were 37 of 54 KB of shared memory; 3.2 -> 4.1 TFLOPS,
  Qwen3.5-4B 16k-token prefill +14%. head_dim 128 uses the same build (+3%: 5.7 -> 5.9 TFLOPS, Qwen3-4B
  16k-token prefill +3.6%); other head sizes keep the shared-memory Q tile. BK = 8 or 32 is slower in both.
- Recurrent / conv layers: conv history in registers; Inkling conv token-parallel; DeltaNet
  stages q/k/v + per-token scalars in shared memory with 8-lane rows and two reductions per step
  (decode keeps the old 32-lane kernel, faster for 1-4 tokens).

### Decode (1-8 tokens)
- **int8 matvec** (`qmv_q8.comp`) for matrices >= 1M weights (not Q8_0): block-level unpack
  (`dqi32`, one 32-weight block per lane: one address / scale computation, a few wide loads).
  Decode was **instruction-bound** (~85 instructions per 8 weights before), not bandwidth-bound.
- IQ lookup tables staged in shared memory (16 rows per workgroup); IQ signs applied packed
  (grid bytes are nonzero, so a byte-wise negate never carries).
- Parallel MoE top-k (rank = number of higher-scored experts), two-pass argmax, 512/1024-thread
  norms with subgroup reductions.

## What worked (with numbers)

| Change | Effect |
|---|---|
| int8 prefill matmul | Q4_K micro-bench 1.36 -> 0.75 ms; dense prefill +50-60% |
| Register prefetch in int8 matmul | 1.36 -> 0.77 ms (was 1.12 ms without prefetch) |
| Scalar scale arrays + skip min term | Q6_K 0.98 -> 0.73 ms, Q8_0 0.72 -> 0.63 ms |
| Q2_K sub-scale folded into int8 weights (q*sc <= 45) | Q2_K matmul -6% |
| Split-K (fp and int8) | Xing 24-row F16 matmul 1437 -> 149 us; Qwen3.8 48-row projections |
| Flash attention + padded rows + prefetch | attention per call 2-2.3x faster |
| VALVE mixed fp16 dot for QK | attention -5-10% |
| MoE chunk size (Inkling VRAM-sized, Xing 1024) + 64-col grouped tiles | Inkling prefill ~2-3x on long prompts |
| int8 decode matvec + block-level unpack | Qwen3.8 IQ2_S decode 15 -> 35 tok/s |
| IQ1 grid in shared memory | IQ1_S matvec 258 -> 121 us |
| IQ1 grid pre-transformed to 8 (g + 1) per byte (new 4096-word table at [8592, 12688)), so the unpack is one `sub_bytes` per word instead of the borrow-free g + 1 formula; that table in shared memory (the block decoder had been reading the global copy) | IQ1_S matvec 75.6 -> 56.5 us (225 -> 308 GB/s); batch 2 68 us |
| Sign byte-mask table for IQ2_XS / IQ2_S block decoders (shared memory, per KSIGNS index / raw sign byte; negate as (g ^ M) + ((M >> 7) & 0x01010101) instead of deriving the mask from 4 sign bits) | IQ2_XS 77.8 -> 75.5 us, IQ2_S 84.4 -> 82.8 us; Qwen3.8 IQ2_S decode 36.2 -> 36.3 tok/s |
| Opt-in `OCAK_PREFILL_Q256=1`: prefill activations with one int8 scale per 256 values (quant_q8 -DGROUP256, same layout); qmm_q8 -DACT256 keeps acc in units of the current activation scale and rescales once per 256, so the fix-up drops the d_w * d_x multiply (lossy: 1.6-1.9x the int8 rounding error in vk_qmm_int8_matches_qmv; Qwen3.8 greedy text identical for ~70 tokens of a summary, then a different wording; count-test passes) | matmul +1-7% (IQ2_XS 2.97 -> 2.78 ms, IQ2_S 2.96 -> 2.80); Qwen3.8 IQ2_S prefill 300.5 -> 313.6 tok/s |
| Q3_K block decoder: the 12 scale bytes as three word loads instead of four byte loads per block (timing experiments: byte loads ~28% of the kernel, unaligned-word funnels ~11%), and decode from aligned words then realign each result once (110-byte superblocks sit at offset 0 or 2 mod 4) | Q3_K matvec 155 -> 110 us (247 -> 347 GB/s); Qwen3.8 Q2_K decode 27.0 -> 29.9 tok/s, with MTP 41.9 -> 45.8; output identical |
| Same word-load treatment elsewhere: Q4_K / Q5_K scales as three aligned words, Q6_K realign-once + one 16-bit scale load, IQ1_S / IQ1_M / Q2_K adjacent scale bytes as one load | Q4_K 146.6 -> 140-142 us, Q6_K 198.5 -> 195.7 us; IQ1_S / Q2_K unchanged (already one or two loads); output identical |
| JSON mode (`json_mode`): token bytes decoded once per tokenizer (the GPT-2 char->byte map was rebuilt per call), one grammar scratch state per token instead of a clone per byte, and the vocabulary mask cached as a bitset keyed by the exact grammar state (strings / numbers repeat it) | mask per generated token 990 ms -> 0.24 ms on a cache hit, ~11 ms on a state change (248k vocab) |
| JSON mask on a state change (cache miss): per-state table of accepted first bytes, skip leading whitespace that is a no-op in the current state, accept plain string bytes without stepping inside strings, end-of-generation ids handled once, flat token-byte table | miss 11 ms -> 1.0-1.3 ms between values, 2.3-2.9 ms in strings / numbers (same allowed sets) |
| Sampler: streaming top-k scan for top_k <= 1024 (no full-vocabulary copy / partition); plain temperature computes each exp once | top_k=40: 0.66 -> 0.33 ms per draw; plain T: 1.60 -> 1.19 ms |
| Batched path (prefill, MTP verify): `add` + `rms_norm_batch` fused into `add_rms_norm_batch` (one workgroup per row, bit-identical to decode's add_rms_norm), including the layer-closing add with the next layer's attn norm | Qwen3.8 IQ2_S MTP decode 50.1 -> 50.5 tok/s; output identical |
| Page-table upload skipped when unchanged (it changes once per 16-token page; each upload was a submit + fence wait) | Qwen3.8 IQ2_S decode 36.2-36.3 -> 36.4-36.5 tok/s (small model: no measurable change) |
| Batched MTP prompt warmup (`warmup_kv_batch`: two uploads + one submit per 128 rows with batched norms / qmm / rope / kv_write, instead of two uploads + a submit per token) | 500-token prompt with MTP on: 308.2 -> 317 tok/s (MTP off: 319.8); same acceptance (75/115 on an 833-token summary) |
| Readbacks recorded into the compute submit (`Recorder::finish_and_read`) for decode / verify / drafter, and the drafter's inputs written with `vkCmdUpdateBuffer` (`Recorder::update`) instead of separate upload / download submits | Qwen3.8 IQ2_S MTP 51.7 -> ~51.9 tok/s (+0.5%, near noise); plain decode unchanged; output identical (greedy and seeded sampled) |
| Model load: background sequential read of the file into the page cache when it is not already resident (mincore sample), and pipelined weight uploads (`upload_async`: two staging halves / fences, CPU copy of one tensor overlaps the DMA of the previous) | Qwen3.8 IQ2_S (8.4 GB) cold load 5.2-5.8 -> 4.3 s (disk reads 2.5 GB/s: ~3.4 s floor), warm 1.47 -> 1.15 s |
| Xing MLA prefill attention: new `mla_attn_prefill_f2.comp` (scores with VK_VALVE mixed-float dot on packed-fp16 Q; 16 lanes per head, each lane computes two consecutive tokens so every shared-memory read feeds two rows; one key tile per token pair); the fallback kernel also shares tiles across 2 tokens | 15.7k-token prompt 481 -> 532.7 tok/s (fallback 488) |
| Xing decode: per-head absorbed projections (wk_b, wv_b) as one indexed matvec over the head slices (`qmv_id_batch` with identity ids) instead of 32 dispatches each per layer (2,560 per token) | decode 45.0-45.4 -> 46.2-46.7 tok/s; output identical |
| Inkling decode attention: split-K (`inkling_kv_store` + `inkling_attn_split` per (kv head, 256-key range) for all 3 query heads of the group, 16 lanes per key with coalesced rows and clustered-add scores incl. the relative-bias term + `inkling_attn_merge` with sink and gate) instead of one workgroup per head walking the whole context (old kernel: `OCAK_INKLING_ATTN_OLD=1`) | decode at 5.7k context 12.6 -> 24.2 tok/s (short context 23.8 -> 24.8); output identical at short context, last-bit differences at long context (current K/V now read back from the fp16 cache) |
| Inkling prefill attention: `inkling_attn_prefill_f2` (QK with VK_VALVE mixed-float dot), and in both variants 128-bit shared reads everywhere in the hot loops (Q row held in registers as packed fp16 after a shared-memory exchange, K/V rows of 17 uvec4 with lane `sub` scoring keys `sub + 4j`, P and relative-bias rows as vec4, 16 consecutive output dims per lane); LDS 46 -> 31 KB | kernel 761 -> 613 ms on a 4.4k-token prompt (FDOT2 alone: 652 ms; was 15% of GPU time); prompt 727 -> 743 tok/s; parity cosine vs CPU 0.99881 -> 0.99908 (fallback 0.99925); long-context count output identical, short-prompt greedy text diverges after ~10 lines (fp16 dot rounding) |
| Inkling / Xing greedy decode: device-side argmax (`forward_argmax`; Inkling's softcap is monotonic so the pick is exact) and hidden / logits read back inside the forward submit (`finish_and_read`, no per-token 800 KB allocation) | Inkling decode 24.4 -> 25.2 tok/s (+3%, A/B alternating runs), Xing 46.4 -> 46.9 tok/s (+1%); greedy output identical |
| Tokenizer: special tokens matched only at bytes that can start one (first-byte table, skip ahead), BPE merge table as nested maps looked up by `&str` (no two `String` clones per pair check) | 16k-token encode with special parsing 8.3 -> 3.4 ms, plain 4.2 -> 3.9 ms; ids identical |
| Parallel shader compilation in `build.rs` (all 229 modules as jobs on `available_parallelism` threads) | ocak-vk clean shader build ~7x parallel |
| Retired the 11 legacy 8-token float `qmm_*` kernels: 9..31-token batches the int8 path declines (Q8_0, matrices < 1M weights, float formats) now run the small-batch matvec (`qmvm`) in groups of 8 tokens; only k % 32 != 0 falls back to per-token matvecs | 18-token prompt: Inkling 31-32 -> 37-38 tok/s (+19%), LFM3 389-393 -> 434-437 tok/s (+11%), others unchanged; Inkling 13-token prompt matmul GPU time 44 -> 33 ms (Q8_0 30.7 -> 20.5 ms, BF16 5.3 -> 2.2 ms, F32 6.9 -> 9.8 ms); parity vs CPU / libllama slightly better (Qwen3.5-4B 0.999396 -> 0.999548 vs libllama); greedy text diverges late on some models (summation order) |
| Parallel MoE top-k | 235 -> 8 us per call (Inkling decode +40% with the int8 work) |
| Two-pass argmax, wide norms | argmax 252 -> 5 us, add_rms_norm 11 -> 3.7 us |
| Split-K decode attention: 64-token chunks (were 256: each of 8 waves walked 32 tokens serially at ~500 context) and split from 128 tokens (was 512) | minicpm5 decode +6% at 128 tokens, +12% at 512, +5% at 1900; Qwen3.5-4B +2-3% |
| GQA split-K decode attention (`attention_split_gqa.comp`, GMAX=4/8): one workgroup per (KV head, up to 4 query heads, split) loads and dequantizes each Q8 K/V row once for the group; 4 waves, chunk max(32, n_t/40) tokens (~40 splits); `OCAK_ATTN_GQA=0` restores the per-query-head kernel | decode at 5.5k context: minicpm5 (16q/2kv) 106.7 -> 125.6 tok/s (+18%), Qwen3.5-4B 93.3 -> 98.5 (+5.6%); at 512-1024: minicpm +2-4%, Qwen +0.5-1%, Qwen3.8-27B +0.5-1%; counting to 1000 identical |
| GQA decode attention, head_dim <= 128 build (`attention_split_gqa4_n1`, NJ = 1): the default build sizes the query / accumulator registers for head_dim 256 (2 words per lane), half of them idle at 128 | Qwen3-4B decode at 16k context 52.9 -> 61.1 tok/s (+16%), 2k 104.5 -> 108.2 (+3.5%); Nanbeige4.3-3B at 8k 44.7 -> 51.3 (+15%); kernel 198 -> 153 us per call at 16k |
| Prefill chunk 512 tokens (was 256) for models whose file is at most half of VRAM; larger ones keep 256 (activation buffers cost ~0.3-0.6 MB per token). Grid profile on minicpm5: the k/v matmuls (m = 256) ran 8 workgroups (16 with split-K) per 256-token chunk on 40 CUs, 1.8x llama.cpp's per-512 time | prefill +3-8% (minicpm5 2500 -> 2705, LFM3 +6%, LFM2.5 +4%, Qwen3.5-4B / Qwopus / Ornith +3-4%); 27B models unchanged (256); greedy identical except Ornith (hybrid DeltaNet chunk boundary moves; MTP still lossless) |
| Last layer of a batched prefill: FFN only for the chunk's final row when only the final token's logits / hidden are read, and skipped for non-final chunks (llama.cpp does the same; its op table shows 82 gate/up matmuls + 2 matvecs for 42 layers). Paths that collect every row's hidden state (MTP warmup, verify) keep the full layer | prefill +1.1-2.3% (minicpm5 2714 -> 2749, LFM2.5 +2.2%, Qwen3.5-4B +1.6%, Qwen3.8-27B +1.1%); greedy output identical on 5 models incl. a 500-token prompt |
| Prefill attention (hd 128): 16-key tiles instead of 32 (LDS ~42 -> ~29 KB per workgroup, 4 instead of 3 per WGP), after hoisting the staging index math out of the tile loop | serialized kernel 381 -> 317 us at 512 tokens, but end to end much more (overlap with neighbouring dispatches): minicpm5 prefill 2875 -> 3194 tok/s at 512 tokens (with the last-layer skip), 1745 -> 2125 at 5.5k (+22%); vs llama.cpp now -5% at both 512 (3194 vs 3368) and 4096 tokens (2450 vs 2571) |
| `attention_merge`: subgroupMax/subgroupAdd instead of two 7-step LDS tree reductions, and 4 independent accumulators in the per-dim loop over splits (one serial load chain before) | merge 8.2 -> 3.1 us at 40 splits, 12.8 -> 4.5 us at 80 (minicpm5, serialized profile) |
| Split-K decode attention from 32 attended tokens (was 128; `OCAK_ATTN_SPLIT_MIN`): below 128 the single-pass kernel ran one workgroup per query head (4-32 on 40 CUs), 13-21 us per call against 7-8 us for the GQA split + merge (Dec 2026) | `--prompt-tokens 16 --decode-tokens 128`, prompt lookup off, 2 runs each: gemma-3-1b 269.4 -> 283.3 tok/s (+5%), Gemma 4 E2B 141.4 -> 148.1 (+4.7%), Qwen3-4B 119.9 -> 121.6, Qwen3-1.7B 239.8 -> 244.3, minicpm5-2b 181.7 -> 185.4, gemma-3-4b 133.0 -> 134.7, Nanbeige 71.3 -> 72.0, Qwen3.5-4B 108.5 -> 108.9, LFM2.5 unchanged; 0 / 16 / 64 equal to 32 where measured |
| Int8 decode matvec (`qmv_q8.comp`) for Q5_0 and Q4_0 (`dqi32`: nibbles plus Q5_0's high bits expanded to bytes with one multiply, minus 16 / 8 per byte), so their decode no longer runs the float `qmvm` kernel; prefill unchanged (`qmvq_index` extends `qmmq_index`) (Dec 2026) | grid profile: gemma-3-1b `ffn` Q5_0 6912x1152 26.0 -> 19.6 us/call; Qwen3-1.7B requantized to Q4_0 (`llama-quantize --allow-requantize`) 25.0 -> 20.2 and 15.9 -> 11.9 us; decode, prompt lookup off, 2 runs: Qwen3-1.7B Q4_0 226.5 -> 252.0 tok/s (+11%), gemma-3-1b 281.0 -> 286.1 (+1.8%); count-test passes on both; greedy text changes like the other int8 formats |
| Int8 prefill matmuls for Q5_0 and Q4_0 (`qmmq` / `qmmq16` / `qmmqg` / `qmmq256`, same `dqi8` unpacker as the decode matvec; dense and MoE-grouped) instead of the tiled float kernel (Dec 2026) | `--decode-tokens 32`, prompt lookup off, 2 runs each: Qwen3-1.7B requantized to Q4_0 prefill 2523 -> 4400 tok/s at 512 tokens (+74%), 2510 -> 4353 at 2048; gemma-3-1b (Q5_0 FFN) 4811 -> 6556 at 512 (+36%), 5643 -> 8138 at 2048 (+44%); decode unchanged; `kv-probe` logits vs the float path cos >= 0.9992, same top-1 / top-5 at all 4 prefixes; count-test passes on both |
| Int8 routed-expert matvec for Q8_0 (`qmvqi_q8_0`; Qwen4 pre-quantizes the expert input for it like Q4_K / Q6_K / IQ4_XS), for Q8_0 MoE GGUFs (a user's Qwen4-35B-A3B Q8 on an RX 6900 XT ran well behind Strata) (Dec 2026) | `vk_decode_shapes_bench`, Qwen4-35B-A3B expert shapes, 8 of 256 experts, VRAM-resident: gate/up (k 2048, m 512) 40.9 -> 35.1 us (218 -> 254 GB/s), down (k 512, m 2048, one input row per slot) 42.4 -> 40.2 us; loading each 34-byte block as 9 aligned words instead of 8 `bytes4` measured the same (reverted). Inkling (4 Q8_0 expert layers, host-resident experts, PCIe-bound): decode 42-43.5 tok/s either way, count-test passes. No local Q8_0 Qwen4 (60 GB does not fit 32 GB RAM + 12 GB VRAM), so the end-to-end effect there is unmeasured |
| Int8 routed-expert matvec for Q5_K (`qmvqi_q5_k`; Qwen4 pre-quantizes the expert input for it) (Dec 2026) | `vk_decode_shapes_bench`, Qwen4-35B-A3B expert shapes, 8 of 256 experts, VRAM-resident: gate/up (k 2048, m 512) 59.0 -> 42.7 us (1.38x), down (k 512, m 2048) 58.9 -> 45.8 us (1.29x); `vk_qmv_id_matches_classic` covers it. No local model has Q5_K experts, so no end-to-end number |
| CPU expert rows for IQ3_S with one activation scale per 256 (`Q8KAct`, `dot_iq3s_q8k`, like `dot_iq2xs_q8k`): integer accumulation over the superblock (Dec 2026) | `iq_expert_gemv_bench`, one thread, k 4096 x m 768: 374.8 -> 331.3 us hot (1.13x), 354.5 -> 330.6 us cold (1.07x); error vs the f32 reference below 1e-2 of the row magnitude (`iq3s_q8k_matches_f32_reference`). Matters for NemoChonk IQ2_S, whose 2 IQ3_S `down` layers can land on the CPU tier |
| int8 matvec in 8-token groups for 9..31-token batches (short prompts; used to fall back to the old 8-token float kernels at ~1.4 ms per call) | Qwen3.8 IQ2_S 12-token prompt 22 -> 115 tok/s; Qwen3.5-4B 219 -> 337 |
| MTP verify with device-side argmax for plain greedy sampling (no 2 x vocab logits download / CPU sampling) | verify host overhead 6.7 -> ~1.4 ms; Qwen3.8 IQ2_S (borrowed head) 40.4 -> 46.8 tok/s, Q2_K 32 -> 38 |
| MTP verify: DeltaNet / conv kernels write the post-token-0 rollback state from registers (was: per-token dispatches + copies with transfer barriers in all 48 layers) | verify 33.6 -> 32.7 ms; IQ2_S 47.8 tok/s |
| Host-cached staging buffer (was write-combined: CPU reads ~200 MB/s) | 1 MB logits download 4.5 -> 0.2 ms; sampled decode Qwen3.8 IQ2_S 26.5 -> 33.7 tok/s |
| MTP for sampled decoding by default (sample from the target logits, accept the draft iff it equals the sample: exact, same draw count per token) | Qwen3.8 Q2_K at T=0.7: 24.5 -> 37.9 tok/s |
| Sampler without a full-vocabulary sort when top_k = 0 (O(n) for plain temperature; growing top-M prefix for top_p / min_p) | top_k = 0 sampling 8.0 -> 1.8 ms per token (248k vocab) |
| Drafter KV gap fill: feed the accepted (hidden, draft) pair to the MTP layer's KV (it skipped one position per accepted draft) | acceptance +1-2 points, ~+1% |
| Multi-draft greedy MTP: chained drafts (drafter's own output hidden), one 2..4-token verify, per-token rollback snapshots written by the DeltaNet/conv kernels, adaptive 1 vs 2 drafts (EMA of second-draft acceptance) | Qwen3.8 Q2_K story 39 -> 44.4, code 48.7; IQ2_S (borrowed head) code 50.4 -> 54.8 tok/s; output identical |
| Multi-draft MTP for sampled decoding (logits per verified position; sample each in turn, keep drafts while they equal the samples) | Qwen3.8 Q2_K at T=0.7: 34.8 -> 36.6 (story), 38.9 -> 41.7 (code); seeded output identical to MTP off |
| Borrowed MTP head (`OCAK_MTP_FROM=<gguf>`): Qwen3.8 IQ2_S has no NextN layer, the Q2_K file of the same model does | IQ2_S decode 34.7 -> 40.4 tok/s, 74% acceptance, output identical |
| Qwen4: record with deferred barriers like every other executor (`OCAK_QWEN4_DEFER=0` restores a barrier after every dispatch). Before, the down experts' cache fill could not overlap the gate/up matvecs, nor the shared expert the routed ones, nor q/k/v or the router each other, so the earlier "overlap" commits measured as no gain | Decode, 512-token prompt, 3 interleaved pairs each: MTP on 69.1 -> 72.2 tok/s (+4.5%), MTP off (prompt lookup) 54.2 -> 57.7 (+6.5%); prefill unchanged; output byte-identical on short / 650-token / 16k-needle prompts, no hazards under sync validation (`VK_LAYER_VALIDATE_SYNC=1`) |
| Qwen4 indexer: block scoring moved out of `idx_topk` into its own dispatch over (64-block tiles, tokens) (`idx_score`); `idx_topk` keeps the per-token radix select. Before, a decode step scored every visible block inside one workgroup per token, i.e. on one CU | Decode `idx_topk` at 16k context ~1030 us -> ~60 us per call (x10 indexer layers); decode after an 11k-token prompt 45.9 -> 57.7 tok/s (+26%, 3 interleaved pairs); prefill unchanged; output byte-identical (same per-block arithmetic) |
| Gemma 4 `per_layer_token_embd` (1.5-1.8 GiB, ~7 KB gathered per token) in host-visible memory like an untied `token_embd`, on Vulkan and HIP; the dense layer-placement budget no longer counts host-placed tables as VRAM | E4B: -1.8 GiB VRAM on both backends, decode 81.9 vs 81.8 (Vulkan) / 61.3 vs 61.4 (HIP), prefill at 512 tokens 1637 vs 1637, text identical, load +0.27 s; Qwen3.8-27B Q2_K keeps 55 instead of 52 of 64 layers in VRAM: decode 14.7 -> 17.2 tok/s, no eviction at 16k context |
| HIP multi-slot decode: each slot runs the single-sequence GQA split-K decode attention (its query rows, page-table slice and position) instead of `attention_slots_f16` (one wave per head and slot walking the whole context) | Qwen3-4B, 2 concurrent requests: 7k-token context 2.1-3.0 -> 28.8-30.0 tok/s each, short context 51-53 -> 77-79; short-context replies identical to solo |
| Gemma 4 concurrent requests decode as one batch through the batched layer loop (one row per slot: RoPE, KV write and split-K attention at the slot's position and page table) instead of one slot after another; Vulkan and HIP | Aggregate decode, 1 / 2 / 4 / 8 slots (was flat at the 1-slot speed): E4B Vulkan 80 / 151 / 258 / 379 tok/s, 12B Vulkan 41 / 72 / 134 / 201; E4B HIP 62 / 108 / 126 / 166, 12B HIP 34 / 60 / 85 / 108; tokens identical to solo runs (6 slots, prompts past the 512-token window) |
| HIP multi-slot decode, all slots in one launch: RoPE and the KV write through `rope_slots` / `kv_write_slots` (Gemma 4 rows used one launch per slot), split-K attention and its merge through `attention_split_f16_slots` / `attention_merge_f16_slots` (grid z = slot, positions and page-table offsets read from `slot_meta`), and unrolled bit-identical float matvec kernels for 4 to 8 rows (Gemma 4's per-layer embedding matrices: `qmv_f32` 110 -> 28 us per call at 8 rows) | Gemma 4 E4B HIP aggregate decode, 1 / 2 / 4 / 8 slots: 63 / 110 / 128 / 171 -> 63 / 121 / 190 / 275 tok/s (Vulkan 82 / 155 / 265 / 389); Qwen3.5-4B HIP 86 / 152 / 215 / 283 -> 86 / 155 / 224 / 301; tokens identical to solo runs. Not a gain: unrolled 4 to 8 row kernels for the quantized types (`qmv_q4_k` stays at 87 us per call at 8 rows, ALU-bound), dropped |
| Expert-cache lookups in token groups (`moe_cache_resolve` id offset): a batch whose routed ids exceed one lookup (32 ids, i.e. more than 4 slots at 8 experts per token) ran the host-resident experts straight from host memory over PCIe | 8 concurrent requests: Qwen3-30B-A3B 30.7 -> 155 tok/s, Gemma 4 26B-A4B 34 -> 104 tok/s (aggregate); tokens identical to solo runs |
| Sampler: without top-k, logits more than 30 temperatures below the best (weight < e^-30) are left out before the softmax / nucleus pass; top-k above 64 keeps a heap instead of an O(k) minimum search | 248k vocab, model-like logits: top-p 1.29 -> 0.17 ms, plain temperature 1.11 -> 0.17 ms per token; top-k 1000 2.18 -> 0.50 ms (`sampler_speed`); a flat distribution costs up to +0.4 ms (nothing filtered) |
| Qwen4 greedy verify reads back only the per-row argmax, not `bt x n_vocab` logits (~1 MB per row) | ~1% of a verify step (estimate); output identical |
| Q4_K / Q5_K `dqi8` (prefill loader): d/dmin and the 12 packed scale bytes read as four aligned word loads (`unpackHalf2x16` + shifts) instead of 4 byte loads + 2 `f16at` (Dec 2026; also tried and measured against the audit's other shader items: pipeline-bind caching changed nothing, `kv_write` / `quant_q8` / norms are < 3% of GPU time) | bit-identical; `vk_qmm_tiled_bench` Q4K 2.565 -> 2.488 ms; prefill (1024 tokens, alternating old/new binaries): Qwen3-4B 1818 -> 1845-1891 tok/s, minicpm5 2962 -> 3017, Gemma 4 E4B 1440 -> 1462; decode unchanged |
| Vulkan decode: submit the first 4 layers while the CPU records the rest (`Recorder::split`, on by default for >= 8 layers; `OCAK_VK_SPLIT=0` off, `=N` picks the layer; `OCAK_VK_PROF_RECORD=1` prints record vs submit+GPU time per token) (Dec 2026, from the Vulkan audit; its premise, recording > 15% of a token, did not hold: 5-9%) | alternating runs, tok/s: Qwen3-1.7B 219 -> 237, Qwen3-4B 111 -> 117, Qwen3.5-4B ~100 -> 105, gemma-3-1b 267 -> 286; Gemma 4 E4B 85.4 -> 90 and E2B ~91 -> 95.8 once the split also covers its batched one-token path (`forward_batch_chunk`; layer 8 equals 4 on E4B but not E2B); split layers 2-6 equal, 14 less; greedy output byte-identical on 3 models, mtp_lossless and the counting tests pass on vk and hip. Same audit: page-table upload (once per 16 tokens, < 0.1%) and a shared VkContext for the encoders (~72 MiB VRAM each) were not worth doing |
| Qwen4 Vulkan prefill (`rec_routed`): stage `down` experts into `stage[2]` *after* the pre-`qmm_grouped` barrier so the PCIe copy overlaps the `gate`/`up` grouped matmuls instead of serializing before them (Dec 2026) | Qwen4-35B-A3B UD-IQ4_XS, 1126-token prompt, interleaved runs: 561.5 -> 573.9 tok/s (+2.2%) and 554.8 -> 572.3 (+3.2%); greedy output byte-identical |
| Qwen4 Vulkan MTP: replace blocking `ctx.upload` submits in `mtp_draft_step` with `rec.update`, compute `enorm(e)` once per `rec_mtp_block` instead of 4 times, and fold 1-row `mtp_warm_rows` gap-fills into the next `mtp_draft_step` submit (Dec 2026) | Qwen4-35B-A3B UD-IQ4_XS, 128-token MTP decode, interleaved pairs: `rec.update` + 1x `enorm` 68.7 -> 70.1 tok/s (+2.0%); folding 1-row gap-fills removes 58 blocking submits per 128 tokens; greedy output byte-identical |
| Qwen4 Vulkan `qmvqi_iq4_xs` + `prequantize_q8_deferred` in `rec_routed` (`record_head` closure): pre-quantize row 0 of `mixed` in parallel with `fill(gate/up)` so `qmv_id_batch` hits `q8_cache` after `fill(down)` with zero extra barrier, and enable the int8 routed-expert kernel for `IQ4_XS` (Dec 2026) | `qmvi_iq4_xs` 44.1 -> 36.5 us/call (-17.2%); Qwen4-35B-A3B UD-IQ4_XS 128-token decode, 3 interleaved pairs: MTP off 64.1 -> 66.1 tok/s (+3.2%), MTP on 69.1 -> 70.6 tok/s (+2.2%) |
| Qwen4 Vulkan batched KV-only `mtp_warm_rows` and folded 1-row gap-fill (`rec_mtp_kv_only` + `rec_full_kv_only`): warming the MTP drafter's KV/indexer caches skips Q projection, attention, output projection, and the FFN/MoE block, and batches up to 255 prompt-warmup rows in one pass (Dec 2026) | Qwen4-35B-A3B UD-IQ4_XS, interleaved pairs: 255-row warmup 140.7 -> 1.7 ms (83x), 545-token prompt TTFT 485.8 -> 563.3 tok/s (+16.0%); 128-token MTP decode 71.8 -> 73.4 tok/s (+2.2%, draft+gap-fill 186.3 -> 153.4 ms); same acceptance and byte-identical greedy output |
| Multi-entry `q8_cache` (4 entries, preserved across `moe_cache_fill` and `qmv_id_batch`), `qmvq_q8_0` enabled for wide large Q8_0 matrices (`k >= 4096` and `>= 2M` weights, keeping Inkling's narrow Q8_0 layers on the float path and keeping `batch=1` vs `2..8` identical), and `rows_buf` removed in `qwen4_vk.rs` by reusing dead `e_tmp` (-32 MiB VRAM) (Dec 2026) | Qwen4-35B-A3B UD-IQ4_XS 128-token decode, interleaved pairs: MTP on (`DRAFTS=1`) 73.2 -> 79.0 tok/s (+7.9%, peak 79.6), `DRAFTS=2` reaches ~78-80 tok/s; Inkling-2-Mini untouched |
| Qwen4 adaptive 1-vs-2 MTP default (`OCAK_MTP_DRAFTS` default 2 for `native_mtp`, `chain_ema >= 0.65` threshold vs 0.50 for dense models to match MoE's higher verify cost) (Dec 2026) | Qwen4-35B-A3B UD-IQ4_XS, 160-token decode: Rust code 78.5 -> 83.8 tok/s (+6.8%), counting 97.1 -> 109.4 (+12.7%), prose 79.2 vs 78.9, low-acceptance story 72.5 vs 72.6 (backs off to 1 draft cleanly) |
| Wide 1-workgroup-per-row `qmv_f16_wg` (128-bit `uvec4` loads, 1..4 tokens) for wide F16 matrices (`k >= 2048, m <= 512`, e.g. Xing4.0 `hc_*_fn` 24x14336) and int8 routed-expert `qmvqi_iq3_s` / `qmvqi_iq3_xxs` (Dec 2026) | Xing4.0-29B-A4B-IQ3_M: `hc_*_fn` 48.2 -> 4.0 us/call (12.1x, 123.3 -> 9.8 ms), `iq3_s` experts 28.9 -> 20.4 us/call (-29%), serialized GPU time 764.4 -> 647.1 ms (-15.3%, serialized decode 39.1 -> 47.1 tok/s), 128-token wall decode 51.4-52.1 tok/s (mean 51.8) |
| Wide 1-workgroup-per-row `qmv_f32_wg` (128-bit `vec4` loads, 1..4 tokens, `k >= 2048, m <= 512`) and relaxed `qmv_bf16_wg` (`k >= 2048, k % 8 == 0, m <= 512` instead of `k % 2048 == 0`) (Dec 2026) | Gemma 4 E4B: `per_layer_model_proj` F32 12.5 -> 7.8 us/call (-38%, 16.8 -> 10.1 ms) and BF16 12.3 -> 4.9 us/call (-60%, 16.6 -> 6.4 ms), serialized GPU time 358.5 -> 347.1 ms (-3.2%, decode 73.7 -> 75.3 serialized / 87.7 wall); Inkling-2-Mini: F32 `[16x1x1]` 47.9 ms -> off the hot list (~-3.5% GPU time); also covers Xing4.0 and Qwen4 wide F32 projections |
| HIP MoE (`HipMoeOps`, leaving dense `HipKernels` untouched): wide 1-block-per-row `qmv_f16_wg` (128-bit `uint4`/`float4` loads, 1..4 tokens) for Xing `hc_*_fn` and specialized `qmv_id_iq4_nl` for `wk_b`/`wv_b` instead of `qmv_id_any` (Dec 2026) | Xing4.0-29B-A4B-IQ3_M on HIP: `qmv1_f16` 97.7 -> `qmv_f16_wg` 47.0 ms (39.4 -> 19.0 us/call incl. ~14 us sync), `qmv_id_any` 73.0 -> `qmv_id_iq4_nl` 37.0 ms (58.8 -> 29.9 us/call); 128-token wall decode 37.4 -> 42.0 tok/s (+12.2%), output identical |
| Vulkan `qmvqi` limit raised `count <= 8` -> `count <= 32` (enabling `sdot4` `qmvqi_q4_k` / `qmvqi_q6_k` for 16-expert MoE models like MiniCPM5) and `moe_topk.comp` rewritten from O(n_exp^2) rank loop to O(n_used) subgroup-max + ballot selection (Dec 2026) | MiniCPM5-15B-A2.5B-Q4_K_M: Q4_K experts 43.2 -> 29.5 us/call (-31.7%), Q6_K experts 48.2 -> 42.0 us/call (-12.9%), `moe_topk` 11.2 -> 6.7 us/call (-40.1%), serialized GPU time 517.3 -> 447.8 ms (-13.4%), `tg128` decode 133.6 -> 155.6 tok/s (+16.5%, peak 156.3) |
| HIP MoE (`HipMoeOps`, keeping dense `HipKernels`/`HIP_PRELUDE` byte-identical): 32-weight block-decoder indexed matvecs `qmvid_q8_q4_k_b32` / `qmvid_q8_q6_k_b32`, wave-max + `__ballot` `moe_topk_f32` / `moe_topk_softmax_f32` (using `warpSize` and `__ffsll`), and 1-block-per-row `qmv_f32_wg` for wide F32 routers (`k >= 2048, m <= 512, <= 4` tokens) (Dec 2026) | MiniCPM5-15B-A2.5B-Q4_K_M: `qmvid_q8_q4_k` 70.3 -> 50.1 us/call (-28.7%), `qmvid_q8_q6_k` 65.5 -> 59.2 us/call (-9.6%), `moe_topk_f32` 41.9 -> 26.5 us/call (-36.8%), router `19.8 -> 17.6 us/call`; serialized GPU time 611.0 -> 549.9 ms; `pp512 / tg128` decode 106 -> 127.0 tok/s (+19.8%, short prompt 97.3 -> 133.7); Qwen3-30B-A3B HIP decode 35.0 -> 60.3 tok/s; Xing4.0-29B-A4B-IQ3_M 42.0 -> 44.3 tok/s; dense `minicpm5-2b` untouched (138.3 tok/s @ 512 ctx) |
| Vulkan resident MoE prefill: allow `PREFILL_BATCH = 512` (instead of clamping to 256 when file > VRAM / 2) for fully VRAM-resident MoE models (`moe_gtt_layers == 0` and file + 2 GiB <= VRAM) so grouped MoE matmuls fill ~2x more columns per expert weight pass (Dec 2026) | MiniCPM5-15B-A2.5B-Q4_K_M (8.49 GiB on 12 GB): `pp512` 1705 -> 2101.8 tok/s (+23.3%, now +8.8% vs llama.cpp `1932`); `tg128` 156.2 tok/s; spilled MoEs (`Qwen3-30B-A3B`) and large dense models keep `256` |
| Sampler: reusable `penalty_buf` (sorted run-length scan instead of per-token `HashMap`), reused `w_buf` / `cand_buf`, and two-phase register-threshold scan in `top_k_scan_into` / `top_k_heap_into` (Dec 2026) | 248k vocab `sampler_speed`: `model-like top_k=40` 0.231 -> 0.187 ms (-19%), `top_k=200` 0.250 -> 0.222 ms (-11%), `top_k=1000` 0.501 -> 0.459 ms (-8%); bit-identical |
| MTP tail-only hidden downloads: skip last-layer FFN, `rms_norm_batch`, and GPU->host hidden downloads for non-tail prefill chunks in `VkExec` and `HipExec` (Dec 2026) | `Ornith-1.5-9B` Vulkan 2048-tok MTP prefill 1011.2 -> 1031.4 tok/s (+2.0%); `ci/mtp_lossless.sh` passes 3/3 on both Vulkan and HIP |
| Vulkan `dequant_i8.glsl`: word-aligned loads for `Q3_K`, `IQ4_XS` (4 aligned `w32` loads per 8 weights + scales), and `IQ4_NL` (Dec 2026) | `vk_qmm_tiled_bench` `Q3K` 2.677 -> 2.539 ms (-5.2%, 17.05 -> 17.97 TFLOPS); `IQ4_XS` byte loads cut 4x |
| `ocak-tok`: drop dead `mapped` String + compact 20-byte `Node` + 1/2-byte fast paths in `encode_bpe`, zero-realloc single-lookup `encode_gemma4`, and UTF-8 plain-string fast path in `JsonGrammar::build_mask` (Dec 2026) | 16.4k-tok `encode_bench` plain 1.51 -> 1.37 ms (-9.3%), special 1.48 -> 1.34 ms (-9.5%, identical hash); 248k-vocab `json_mask_bench` in-string miss 8.28 -> 3.89 ms (2.13x faster, exact same 245,687 allowed tokens) |
| Qwen4 Vulkan long-context VRAM: independent 4k `GMtp` KV/indexer capacity + unpooled raw indexer keys (`ix.raw`) in host-visible GTT (`OCAK_QWEN4_RAW_GTT=1` default) (Dec 2026) | 12 GB RX 6700 XT, `Qwen4-35B-A3B UD-IQ4_XS`: max Q8-KV context `336,384 -> 531,200` tokens (+58%); at 131k context VRAM expert budget `4213 -> 5162 MiB` (+949 MiB), resident expert layers `5 -> 6`, cache `37 -> 48 slots/layer`, decode `67.4 -> 69.7 tok/s`; output byte-identical |
| NemoChonk-Nano-95B-A7B IQ2_S Vulkan (12 GB RX 6700 XT, 32 GB RAM, Dec 2026): (1) expert placement sized every MoE layer like the first one, an IQ3_S-`down` layer (1.10 GiB) while 26 of 28 are IQ2_XS (0.89 GiB), so VRAM and GTT held fewer layers than fit: per-layer first-fit gives 7 VRAM + 15 GTT + 6 CPU layers instead of 6 + 12 + 10; (2) CPU-expert layers: routing + latent input read back in the same submit (`finish_and_read`) and the latent output written with `Recorder::update` in the next command buffer (was 3 downloads + 1 upload, each its own fence wait), and the 10 experts split into (expert, 512 / 128-row) tasks over all threads instead of one task per expert; (3) IQ2_XS CPU expert rows with one activation scale per 256 (`Q8KAct`, `dot_iq2xs_q8k`: integer accumulation over a superblock, +-1 sign-byte table): 1.3-1.4x per thread (`iq_expert_gemv_bench`), error vs f32 like the per-32 kernel (5e-4 vs 7e-4 of the row magnitude); (4) int8 routed-expert kernel for IQ2_XS (`qmvqi_iq2_xs`; the float `qmvi` path read VRAM-resident experts at ~45 GB/s) | `ocak bench --prompt-tokens 512 --decode-tokens 64`, 2 runs each interleaved with a HEAD build: prefill 47.7 / 49.5 -> 92.8 / 93.2 tok/s, decode 16.6 / 17.6 -> 31.0 / 31.9 tok/s; 384-token sampled reply (mean of the last 4 32-token windows, 3 runs interleaved): 17.1 -> 27.0 / 27.1 / 30.1 tok/s; whole run including page-cache warm-up 15.8 -> 21-23 tok/s; 604-token prefill 47.5 -> 88 tok/s; count-test passes; greedy text unchanged on a Q&A prompt. `OCAK_NEMOCHONK_PROF=1` prints the per-token split (about 20 ms GPU + readback, 10 ms CPU experts, 3.5 ms final GPU wait) |

Decode matvec bandwidth at Qwen3.8's FFN shape (5120 x 17408, batch 1, from VRAM): IQ2_XXS 321,
IQ2_S 324, IQ2_XS 330, IQ3_XXS 349, IQ3_S 351, IQ1_S 308, Q2_K 351, Q3_K 347, Q4_K 336, Q6_K 368,
Q8_0 371 GB/s (RX 6700 XT nominal 384 GB/s). Large matrices are near the limit.

HIP VRAM headroom (Nov 2026): the HIP runtime takes ~140 MiB on the first stream, and a HIP
process holds ~350 MiB more than Vulkan for the same model. On Qwen3.8-27B Q2_K, the MTP head
(217 MiB) plus lazily allocated verify state (DeltaNet snapshots, ~450 MiB) pushed the process
past 12 GB. amdgpu evicted 140 MiB to GTT (`amd-evicted-vram` in `/proc/<pid>/fdinfo`) and
decode fell to 3 tok/s, against 28 tok/s without MTP. The engine now attaches HIP MTP only when
head + verify state + 256 MiB fit in free VRAM. Getting that model to Vulkan's 55 tok/s with MTP
on HIP needs ~250 MiB of HIP overhead cut.

## Tried and rejected (do not repeat without a new idea)

| Idea | Result | Why (as far as known) |
|---|---|---|
| Register prefetch in the **fp16** tiled matmul | slower (1.41 -> 1.49 ms) | fp16 kernel is compute-bound, prefetch only adds registers |
| Qwen4 expert down (Q6_K, k = 512) with 16 lanes per row instead of 32 (half the lanes idle today) | not built: measured first | `OCAK_GPU_PROFILE=grid` decode: `qmvqi_q6_k [512x8]` moves 6.9 MB in 21.0 us (~328 GB/s), the Q4_K gate/up kernel 4.7 MB in 14.8 us (~319 GB/s), both near the 384 GB/s peak, so the idle lanes cost nothing |
| int8 matmul with **TM = 8** (128-row tiles) | slower (Q4_K 0.73 -> 0.96 ms) | VGPR pressure / occupancy |
| int8 matmul **TN = 8 (128-col) grouped tiles** | slower than 64-col | too many empty columns per expert |
| Grouped int8 for per-16-scale formats *before* the scalar-scale change | slower than fp16 | fix-up cost; fine after the scale rework |
| Removing the fix-up entirely (experiment) | 0.75 -> 0.54 ms | shows the fix-up is ~28%; per-256 activation scales would cut it but cost precision — not done |
| MLA attention: K tile staged as fp32 in LDS | 26 -> 58 ms per call | 2x LDS -> 1 workgroup per CU + bank conflicts |
| MLA attention: 16-byte LDS reads | 26 -> 29 ms | not LDS-instruction bound |
| MLA attention: fp16-typed sources / mixed fp16 dot | no change / slower (37 ms) | — |
| fp16 P with transposed V (mixed dot for P.V) | no gain | transposed V staging cost and bank conflicts |
| DeltaNet: 5 independent reductions per step | slower (688 -> 842 us) | it was not latency-bound; more reduction work costs more |
| DeltaNet new kernel for decode | 2x slower per call than old kernel | staging only pays off over many tokens -> kept old kernel for < 16 tokens |
| Larger dense prefill chunks (512/1024) | no change | dense matmuls already efficient at 256 |
| Decode matvec: unroll 4 steps with all loads first | slower | not memory-latency bound (instruction-bound) |
| Decode matvec: stage activations in shared memory | ~25% slower | per-workgroup copy + LDS size cost more than the saved loads |
| Decode matvec: 32 weights per lane via 4x the 8-weight unpack (relying on CSE) | no gain / Q4_K worse | needed a real block-level decoder (`dqi32`), which did work |
| int8 decode for tiny matrices (< 1M weights) | Xing 37.9 -> 30.5 tok/s | each needs a quantize dispatch + barrier; ~1500 per token on Xing |
| int8 decode for Q8_0 | no gain on Inkling | float Q8_0 matvec is already cheap per weight |
| int8 MoE **expert** matvec (decode) | ~30% less kernel time, no end-to-end change | Inkling decode is bound by PCIe reads of host-resident experts; removed |
| More Inkling experts in VRAM at the cost of prefill buffers | est. +5% decode, -40% long-prompt prefill | not done; 12 GB card |
| Decode matvec: two rows per 32-lane group (share activation loads) | no change per kernel | activation loads are not the limit (cached, overlapped) |
| MTP draft head over only the first N vocab rows (BPE: low ids are common) | N=65536: ~+2-5% (within noise), acceptance 72 -> 69% | marginal, and acceptance would drop for text with high token ids (non-English, code) |
| Fixed 3 MTP drafts per step | slower than 2 (Q2_K 41.0 vs 44.7) | third-draft acceptance too low for its drafter pass + verify row |
| Fixed 2 drafts on low-acceptance text | IQ2_S story 46.7 vs 47.7 with 1 draft | replaced by the adaptive choice |
| Decode Q3_K strided decoder (lane = 8 byte columns -> 8 weights of each of the 4 sub-blocks; each qs / hmask byte loaded once) | slower (155 -> 205 us at 5120x17408) | activation loads quadruple (4 segments x (uvec2 + scale)) and the per-lane scale decode diverges; the block decoder's redundant weight loads hit cache |
| IQ1 decode with 32 rows per workgroup (amortize the 16 KB table copy) | no change (60 us either way) | the copy is not the bottleneck |
| Sign byte-mask table for IQ2_XXS / IQ3_XXS / IQ3_S | IQ2_XXS slower (72.3 -> 73-75 us), IQ3 unchanged | IQ2_XXS / IQ3_XXS replace one KSIGNS read per 8 weights with two mask reads; IQ3 is already near bandwidth |
| int8 path for DeltaNet's 5120x48 Q8_0 `ssm_alpha` / `ssm_beta` when the q8 cache already holds the input | no change (10.6 vs 11.1 us serialized, 36.2 tok/s) | latency-bound: 12 workgroups each walk a serial load chain; skipping both matvecs entirely only gives +1.2% (36.1 -> 36.5), so the ceiling is small |
| Drafting the second MTP token without the CPU round trip (GPU embedding lookup) | not built: estimated < 0.5% | profile: draft passes are 12% of MTP decode (~3.2 ms each, dominated by the 248k-vocab head matvec); a submit + wait + 4-byte read is ~0.1-0.2 ms per chained draft |
| Prefill int8 matmul with double-buffered shared tiles (one barrier per K block instead of two) | no change (Q8_0 2.42 vs 2.45 ms, IQ2_S 2.95 vs 3.01 ms at 5120x17408x256) | barriers are not the limit; the loop is instruction-issue bound (see below) |
| Fuse decode activation quantization into `add_rms_norm` / `rms_norm` (norm kernel also writes the int8 copy; bit-identical, MTP stays exact) | no change (Qwen3.8 IQ2_S 36.2-36.3 tok/s; standalone quant_q8 dispatches halved) | the separate quant dispatch + barrier was not on the critical path |
| Q3_K: fold the -4 offset into the min term (unsigned 0..7 weights, dot(q - 4, x) = dot(q, x) - 4 sum(x)) | no change (154 vs 155 us; 110 us either way after the scale fix) | the kernel was load-bound (byte loads), not ALU-bound; dropped to keep the old bits |
| int8 decode path for Q8_0 matvecs (Inkling's dense Q8_0 tensors, ~290 calls / token on the float kernel) | slower (Inkling decode 24.5 -> 23.8 tok/s) | the float Q8_0 kernel is already cheap per weight; the int8 path adds activation quantization |
| Load: posix_fadvise(WILLNEED) readahead thread | no change (5.5 s cold) | real sequential reads were needed; on a warm cache a read-ahead pass costs ~110 ms, hence the residency check |
| Lazy pipeline creation | not needed | VkContext::new (all ~240 pipelines) takes 16-17 ms warm thanks to Mesa's shader cache |
| MLA prefill: 2 tokens per workgroup alone (halves latent-cache tile loads) | +1% (481 -> 487 tok/s at 15.7k) | not memory-bound: ACO already emits one v_fma_mix per f16 MAC (1088 per key per head), so only fewer MACs or 2-MAC instructions help |
| MLA prefill 2-rows-per-lane layout without FDOT2 (vec2 Q) | slower (485 -> 349 tok/s) | register spills; kept only for the FDOT2 variant (packed fp16 Q) |
| Inkling prefill attention: QK split over head dims (each lane keeps only its 32 Q dims, scores all 32 keys, 32 clustered adds, select own keys) to cut VGPRs (163 pre-sched, occupancy 4 waves / SIMD) | slower (613 -> 736 ms) | the 32 DPP reductions and register selects cost more than the occupancy gained |
| Xing / Inkling load: `upload_async` weight uploads + `prefetch_background` (as in VkExec) | no gain: Xing warm load 1.94 -> 1.99 s; with the prefetch, loads got slower and erratic (Inkling 8.6 -> 13-41 s) | these files do not fit the page cache next to their GTT expert copies on a 32 GB machine: a second full read only evicts pages. Inkling load time is dominated by GTT allocation / host copies, not the VRAM upload path |
| `ocak-hip` Q4_K prefill with `v_mad_i32_i24` integer sub-scale accumulation over 256-element super-blocks (both 64×128 and 64×64 tiles) | 64×128: 2.506 ms (no gain over 2.475–2.499 ms float fix-up); 64×64: 2.90 ms | on 64×128, holding `isc[8][4]` alongside `acc[8][4]` pushes VGPRs from 118 to 153–160 (halving occupancy from 2 to 1 WG/CU); on 64×64, VGPRs drop to 97 but doubling workgroup count / weight traffic costs more than the saved fix-ups. Float-unit `GROUP256` rescale (`qmm_q4_k_g256`, 119 VGPRs) reaches 2.450 ms (18.63 TFLOPS) without extra VGPRs |
| Unabsorbed MLA prefill (decompress K/V per layer: 192 + 128 dims per key instead of 576 + 512) | not built | needs a transposed copy of wk_b (IQ4_NL rows of 128; +160 MB as f16, but Xing already keeps 8-12 expert layers in GTT) and per-context decompressed V buffers (~134 MB at 16k) with key-range tiling; estimated ~2x long-prompt prefill if VRAM allowed |
| Unabsorbed MLA prefill, feasibility numbers (Dec 2026) | not built; estimated ~1.5-1.8x long-prompt (>8k) prefill, little or nothing below ~2k | MACs per (key, query): 32 heads x 1088 absorbed vs 32 x 320 unabsorbed (3.4x fewer), but every key needs 2 x 32 x 128 x 512 = 4.2M MACs to decompress K_nope and V; break-even is ~170 queries per key. Because per-layer decompressed K/V (20 KB/key, 330 MB at 16k) cannot be kept for all 38 layers, prior keys are re-decompressed for every prefill chunk (+~40% of the attention saving at 1024-token chunks, less at 4096). Needs: a transposed `wk_b` copy (+80-160 MB), V decompression through `wv_b` with int8 activations (different rounding from the absorbed path), a new flash-attention shader with 192-wide QK and 128-wide V, and chunk-aware buffers on a card already spilling expert layers |
| Dedupe Vulkan descriptor-set / pipeline layouts at startup | not done | `Pipelines::create` (all pipelines) takes 6.2 ms with Mesa's shader cache warm, 220 ms cold; layout creation is a small part of that |
| Skip the page-table compare when page count + tail page are unchanged | not done (unsound) | freed page ids are reused, so an interior entry can change with the same count and tail; the full compare is a few-µs memcmp even at 128k context |
| GPU token-embedding lookup for HIP Xing / Inkling | not done | Xing's embedding (IQ3_S, untied from the output head) is not on the GPU; uploading it costs ~230 MB of VRAM/GTT on a card that already spills expert layers, to save one CPU row dequant (~µs) per token |
| Pitfall: changing `add_rms_norm` / `rms_norm` thread counts independently | broke lossless MTP (text changed with MTP on) | different reduction order in decode vs verify; int8 quantization amplifies the last-bit difference |
| Driver note | RADV/ACO (Mesa 26.2.6) segfaulted compiling a qmm_q8 variant with a vec4 shared array whose components went unused | scalar shared arrays avoid it |
| MLA prefill: transpose value half in LDS for 16-byte reads (Nov 2026) | slower: Xing IQ3_XXS prefill 974-989 -> 900-906 tok/s | the transposed staging adds more traffic than the 16 -> 4 LDS-read reduction saves; same result as the earlier 16-byte LDS-read attempt |
| GQA decode attention with all 8 query heads of a group in one workgroup (GMAX=8, `OCAK_ATTN_GQA_HPW=8`) | minicpm5 (group 8) slower than two 4-head workgroups (p1024: 144.8-152.5 vs 151.3-154.4 tok/s), worse than the old kernel at small chunks | 8 serial clustered-add reductions per token and ~2x the VGPRs (q + acc for 8 heads); per-workgroup combine loops over 8 heads |
| Vulkan MoE `qmm_grouped` with a compacted tile list + `vkCmdDispatchIndirect` (Dec 2026) | not built: upper-bound experiment says <1% of Xing prefill | capping the dispatch Z at 2..16 on Xing IQ3_XXS (1024-token chunk, 64 experts, ~15k of 16k workgroups empty) shows the empty workgroups cost ~3 ns each (~45 us of a 1687 us `qmmqg_iq3_xxs` call); the drop at low Z is skipped real work |
| MLA prefill (Vulkan): value phase two keys at a time with `fdot2mix` on re-paired fp16 words (P rounded to fp16) | no change (7090 -> 7125 us per call) | dissection by removing phases: scores ~2.2 ms, values ~1.8 ms, fixed overhead (tile loads, clustered adds, exp, barriers) ~1.8 ms of 7.1; the 512-thread workgroup caps registers at 128 and leaves one workgroup per CU, so fewer value instructions do not shorten the kernel |
| HIP grouped MoE matmul with a 16-column tile (BN=16, TN=1) for ~16 tokens per expert | slower: Xing `qmmg_iq3_xxs` 1130 -> 1274 us, Inkling `qmmg_nvfp4` 3060 -> 3756 us | hot experts need twice the workgroups and each repeats the weight dequantization |
| HIP grouped MoE matmul with the IQ3 grid/sign table staged in LDS | no change once correct (1110 vs 1130 us) | an earlier 1.9x was a bug (a base pointer below the LDS array corrupted the reads); the table is L1-resident either way |
| HIP DPP wave reduction (`wave32_sum_f32`) in dense decode attention (`dot`) | no change (MiniCPM5 114.0 vs 114.0, gemma-3-4b 81.1 vs 82.2 tok/s at 4k) | those kernels are not shuffle-bound; kept only in the MLA prefill kernel (-5%), with a unit test |
| HIP MLA prefill with 4 queries per wave (204 VGPRs) | slower than 2 (4428 vs 4219 us/call) | occupancy drops to ~4 waves/SIMD; 3 is worse still (odd grouping) |
| `ocak-cpu` rayon chunk of `m / (threads * 4)` instead of 8 rows | slower (13.7 vs 14.2 tok/s decode, gemma-3-1b) | |
| Vulkan: skip redundant `vkCmdBindPipeline` | no change (gemma-3-1b 248, Qwen3-4B 111 tok/s) | consecutive dispatches rarely share a pipeline; reverted |
| Pitfall: adding or changing any kernel in the shared HIP dense module (`HipKernels` source), even an unused dummy kernel or one appended at the end | dense decode 1.5-2% slower on every dense model (MiniCPM5 146.5 -> 143.9, gemma-3-4b 95.1 -> 93.7 tok/s) | pure code-placement effect from recompiling the module; new kernels for Xing / Inkling go in the MoE module (`HipMoeOps`), which dense models never load |
| GQA decode attention: chunk from a workgroup-count target (n_splits = target / n_kv_heads) | best target differed per model (80 for 2 KV heads, 160 for 4) | both optima were the same ~26-token chunk at 1024 context, so the chunk itself is the right knob |
| GQA decode attention with 2 or 8 waves per workgroup (vs 4) | 2 waves: up to 2x slower at long chunks; 8 waves: idle waves at short chunks | 4 waves x ~6-8 tokens each balanced the per-token chain against workgroup overhead |
| GQA decode attention with 4 or 8 tokens' K/V rows loaded per wave iteration (vs 2) | Qwen3-4B 16k context: 226 -> 268 -> 345 us per call | not latency-bound: more rows in flight cost registers and waves; fewer registers (the NJ = 1 build) helped instead |
| Prefill attention hd 256 with 8-key tiles | 30% slower (990 -> 1307 us) | its LDS is dominated by the 64 x 129-word Q tile, so occupancy does not improve; only the per-tile overhead grows |
| Fold the MTP gap-fill `warmup_kv` submits (one blocking submit per accepted draft) into the next draft submit | not built: upper bound ~2.8% | OCAK_MTP_PROFILE on Ornith (256 tokens): draft 587 + verify 2290 + reject 36 ms of 2997 ms total, so fills plus all other host work are ~83 ms; folding would save only their fence waits (~0.2-1%). Skipping the fills (OCAK_MTP_NOFILL=1) is slower (85.4 -> 84.1 tok/s, RVN 47.8 -> 46.6) because acceptance drops |
| qmm_q8 ACT256: int32 accumulation of `ia * weight_scale` (Nov 2026) | not built | `wsd` only holds the scales of the current 32-column block, so there is no lookahead for a per-256-group integer scale; a fixed scale either rounds small f16 block scales to zero or overflows int32 across blocks, and ACO emits quarter-rate `v_mul_lo_u32` unless operand ranges are provable |
| 4-bit KV cache (`OCAK_KV_QUANT=q4` and `k8v4`, opt-in; Dec 2026): 32-value blocks of 4 data words of nibbles + the f32 scale (5 words, was 9) in `kv_write` and every reader (decode, split-K, GQA split-K, flash prefill, sparse); a page is 16 K rows then 16 V rows, so the two planes can differ in width (`k8v4`: K 9 words per block, V 5) | `q4` memory -44%, `k8v4` -22%, speed unchanged, `q4` small quality cost and `k8v4` almost none | Qwen3-4B, 12k-token prompt, alternating runs: prefill 1858 -> 1880 tok/s (+1.2%), decode 148.2 / 147.8 -> 147.7 / 148.1; VRAM growth on loading with 3000 pages 6413 -> 4725 MiB (-1688 MiB). Qwen4-35B-A3B decode 58.0 -> 58.3. Quality against the Q8 cache (`ocak kv-probe`, 4.4-4.6k-token prompts, KL of the next-token distribution): Qwen3-4B 0.02-0.05 (K at 4 bits alone 0.015-0.15, V alone <= 0.002), Gemma 3 4B 0.002-0.016; a fake-quant probe (Q4-rounded values stored in Q8 blocks) predicted the same numbers before the layout was built. Needle in a haystack at 12k tokens (5 depths x 2): 10/10 on both layouts, both models; `count-test` and `mtp_lossless.sh vk` pass under q4. `k8v4` (K 8-bit, V 4-bit) against the Q8 cache: Qwen3-4B KL 0.0004-0.006, Gemma 3 4B 0.0002-0.002, same top-1 token on every prefix; decode at 12k context 148.8 / 148.6 / 149.0 tok/s (q8 / k8v4 / q4), prefill 1930 / 1939 / 1948; real VRAM with 3000 pages 6512 / 5627 / 4743 MB estimated (-885 MB for `k8v4`); needle at 12k tokens 10/10 on both models; the Q8 logits are byte-identical to before the change |
| 4-bit KV cache on HIP (`OCAK_KV_QUANT=k8v4` / `q4`, which also turn HIP's quantized cache on; Dec 2026): the same block layouts as Vulkan in the dense / hybrid HIP kernels (the `q8` kernel argument became a mode: 0 FP16, 1 Q8, 2 K8+V4, 3 Q4; one `KvGeo` helper gives the per-plane widths, strides and bases, and `kv_load_f16x2` / `kv_store_block` decode and encode either width) | memory against HIP's FP16 default: Q8 -44%, `k8v4` -56%, `q4` -69% | Qwen3-4B on HIP, 12k-token prompt: decode FP16 / Q8 / K8+V4 / Q4 = 86.0 / 84.4 / 84.5 / 84.8 tok/s (-2% for any quantized layout), prefill 925 / 886 / 887 / 887 (-4%). KL against HIP FP16 (`ocak kv-probe --backend hip`, 4.4-4.6k tokens): Qwen3-4B Q8 0.0001-0.003, K8+V4 0.001-0.005, Q4 0.03-0.27; Gemma 3 4B Q8 <= 0.0004, K8+V4 <= 0.0033, Q4 <= 0.0073; top-1 token identical on every prefix. The HIP layout test covers all three layouts (kv_write words against the Vulkan layout, then decode, split-K, prefill and multi-slot attention); count-test passes on HIP under each, `mtp_lossless.sh hip` passes under each; FP16 and Q8 greedy output is byte-identical to master |
| Qwen4 expert prefetch: predict layer l's host experts before its router runs and copy the missing ones while layer l's attention computes (Dec 2026; built on branch `qwen4-expert-prefetch`, `OCAK_QWEN4_PREFETCH=N`) | built, byte-identical, **slower**: not merged | Qwen4-35B-A3B Q4_K_M, 12 GB card, MTP off, 41-slot caches, 300-token decode, interleaved A/B (baseline 58-59 tok/s, +-2 noise). **Prediction works**: the layer's own hyper-connection mix + router on its input residual; logged live next to the real routing, the chain reproduces the routing exactly when fed the residual right before the FFN (100% on every cached layer), and from the layer input (overlapping only the attention) recalls ~84% of the real top-8 on cached layers. Replaying the live trace through the 41-slot LRU: prefetching 8 cuts demand misses 59.5 -> 20.2 per token but copies 66 experts to do it (total copies 59.5 -> 86.4, +45%). **Speed**: width 8: 48.8-51.4 tok/s (-14%); width 12: 43.6; width 5: 54.8-55.1; width 3: 55.8; width 4 with 4 slices: 54.2; the predictor chain alone (8 tiny dependent dispatches per layer, no resolve/fill) costs 59.4 -> 56 (-4.5%, ~0.8 ms/token, as estimated). Slicing each expert copy across 1 / 4 / 8 / 32 barrier phases (a recorder phase hook runs one step after each barrier so the copy shares a phase with the layer's matvecs): 50.9 / 54.8 / ~51 / 48.1 at width 5. No width or slicing beat the baseline. Reading: the serialized `OCAK_GPU_PROFILE` share of `moe_cache_fill` (26.7%) overstates its cost, because serialization removes the overlap the demand copies already get (the down copy shares a phase with the gate/up matvecs); the extra, partly wasted PCIe traffic and 16 more dispatches per layer cost more than the demand stalls they remove. A cheaper chain (one fused dispatch) and a higher-precision predictor would be needed to leave a margin  Follow-ups (same card, MTP off): the fill kernel is not parallelism-bound (`moe_cache_fill` with 8 / 32 / 128 / 512 workgroups per expert: 59.2 / 58.5 / 59.1 / 58.5 tok/s, identical output), so the copy is limited by the PCIe link, which is why extra prefetch traffic cannot win. Replacement policy: replaying 193-463 decoded tokens of real routing through 41-slot caches, LRU 47.0-47.8 misses/token (68.8 on a code prompt), a segmented LRU (protected 3/4) 44.5-46.0 (-3 to -5%), LFU with decay and LRU-2 equal or worse (up to +28%), so LRU is within a few percent of the best simple policy |
| `qmm_q8` with **BK = 64** (two 32-column blocks per barrier pair, double-buffered prefetch registers, shared arrays with a block dimension; Nov 30 2026) | no gain: micro-bench 5120x17408x256 Q4_K 2.532 -> 2.558 ms, Q2_K 2.357 -> 2.502, Q6_K 2.841 -> 2.936, IQ2_S 2.844 -> 2.799, Q8_0 2.662 -> 2.648 | the per-block overhead it halves (barrier, waitcnt, address math) is small next to the 256 dot4 + 131 fix-up instructions, and the doubled prefetch state costs VGPRs / occupancy; same conclusion as double-buffered tiles |
| Qwen4 Vulkan `qmvqi_iq4_xs` without hoisting `quantize_q8` before `fill(down)` (Dec 2026) | serialized kernel 44.1 -> 36.5 us/call (-17.2%), but end-to-end decode flat/slower (MTP off 64.9 -> 63.3) | `quantize_q8` inside `qmv_id_batch` inserted a global barrier right after `fill(down)`, serializing the `down` PCIe copy before `gate`/`up` matvecs; fixed by `prequantize_q8_deferred` in `record_head` (see What worked) |
| Wide 1-workgroup-per-row `qmv_q8_0_wg` for Qwen4 `hc_down` (260x8192 Q8_0, both coalesced byte-load and word-loaded per-block variants; Dec 2026) | slower than `qmvm_q8_0` (22.2 and 24.8 vs 20.2 us/call) | 65 workgroups of 4 rows already saturate the 40 CUs; the 1-wg-per-row variants add LDS reduction overhead (or uncoalesced 34-byte stride for per-block loads) |
| Block-level `dqi32` + `qmvqi_nvfp4` for Inkling's routed `NVFP4` experts (Dec 2026) | slower than float `qmv_nvfp4_id` (97.3 vs 71.0 us/call) | bit-unpacking 32 nibbles with shift/mask/sign/`pack4` costs more ALU than `qmv_nvfp4_id`'s direct 16-entry float LUT; reverted |
| Qwen4 Vulkan P7 (`qmvqi_q4_k_16`, 16 lanes/row for `k = 512`), `moe_cache_resolve` / `moe_topk_softmax` subgroup rewrites, shared-expert overlap for `bt <= 4` after deferred barriers (Dec 2026) | P7: 39.9 -> 38.6 us/call (-3.3% kernel, ~0.3% decode); `moe_cache_resolve`: 5.6 -> 4.2 us/call (-25%, ~0.3% decode); `moe_topk_softmax`: 8.9 -> 8.2 us/call (-8%, ~0.15% decode); `bt <= 4` overlap: 68.4 vs 67.9 tok/s (noise) | all byte-identical, all individually below the ~1% end-to-end threshold |
| NemoChonk decode, Dec 2026: (a) VRAM LRU expert cache for the 15 GTT layers (`ExpertCache`, 31-41 slots of 512 by lowering the reserve or keeping 6 layers resident) (b) `qmv_q8.comp` grid-stride over row groups so a workgroup amortizes its 9 KB IQ-table staging (c) rayon workers spinning through the GPU wait before a CPU-expert layer (d) building IQ grid vectors in registers instead of a stack array in the AVX2 dot kernels | (a) 69-77% hits (offline LRU sim on routing traces: 16 / 32 / 64 / 128 slots -> 26-39 / 44-57 / 62-75 / 84-94%), but GPU time per token unchanged within run-to-run noise (+-15% between identical runs); keeping 6 layers resident moves a 7th layer to the CPU, whose page-cache misses raise CPU time 11 -> 20 ms; (b) `vk_decode_shapes_bench`: no change beyond noise; (c) CPU phase 0.74 -> 0.58 ms per layer but GPU wait 19 -> 30 ms; (d) +3% per thread | (a) during decode the GPU runs at 800-1300 MHz of 2725 (`pp_dpm_sclk`; it idles during the CPU layers), so the instruction-bound IQ2_XS expert kernel reads VRAM at ~70 GB/s and a hit saves little over a ~27 GB/s PCIe read; (c) the spinners starve the main thread that records the next GPU segment; `power_dpm_force_performance_level` is root-only |

### Prefill matmul ISA (RADV_DEBUG=shaders, qmm_q8 non-SCALE16 main loop, Nov 2026)

614 instructions per 32-deep K block per thread: 256 `v_dot4_i32_i8` (42%), 131 for the float
scale fix-up (32 `v_cvt_f32_i32`, 33 `v_mul`, 66 FMA), 64 `ds_read_b64`, 41 `s_waitcnt`, the rest
addressing / loader unpack; 128 VGPRs. Removing the fix-up entirely (wrong results, timing only)
gives 18.9 -> 22.4 TOPS on Q8_0, so the kernel is issue-bound, not memory- or barrier-bound;
SCALE16 formats (IQ2_XS / IQ2_S / IQ1_M / Q3_K / Q6_K) pay the fix-up twice per block. The remaining
big lever is fewer fix-ups (coarser activation scales: lossy). Reference: llama.cpp Vulkan
(build d1e573195) pp512 on Qwen3.8 IQ2_S is 246 tok/s; ocak 296.

### Prefill vs llama.cpp per shape (minicpm5 2B, 512 tokens, Nov 29 2026)

`OCAK_GPU_PROFILE=grid` vs `GGML_VK_PERF_LOGGER=1 llama-bench -p 512` (llama.cpp d1e573195, one
512-token pass): Q4_K gate/up (6144x2048) 872 vs 744 us, Q4_K q/o + down avg 454 vs ~403 us,
Q6_K down 1163 vs 1160 us (equal), k/v (m = 256) 61 vs 60 us (equal since 512-token chunks),
prefill attention 382 vs 309 us per layer. End to end 2705 vs 3368 tok/s. Timing-only
experiment: dropping Q4_K's min fix-up (wrong results) takes gate/up 872 -> 814 us, so the min
term costs ~6% and the rest of the Q4_K gap (~9%) is tile / occupancy, where TM = 8 and
double-buffered tiles were already slower (see above). A separate min-term pass does not pay
(subtracting it re-reads / re-writes the whole output, ~65 us vs ~58 us saved).
Prefill attention (timing-only experiments): without the per-tile K/V loads the kernel takes 273
instead of 381 us; dropping the Q8 scale loads alone changes nothing (cached). Hoisting the
per-thread staging indices (division by the runtime head size) out of the tile loop gave 381 ->
366 us (hd 256: 1073 -> 990 us); the rest is load latency the next-tile prefetch does not hide at
~42 KB LDS per workgroup (low occupancy). Done: 16-key tiles for hd 128 (see What worked).

### HIP prefill regression on Xing / Inkling, found and fixed (Nov 30 2026)

Bisect (`ocak bench --backend hip`, Xing IQ3_XXS, 512 tokens): 201 tok/s at `d4c7a7c`, 158 from
`aab922e` (shared prelude). `OCAK_HIP_PROFILE=1` (per-kernel wall time, synchronizing after every launch,
report at exit) showed one kernel: the grouped MoE matmul `qmmg_iq3_xxs` 3.8 -> 6.8 ms per call. The
kernel source was identical; the prelude's `sdot4_zero` is inline asm (`v_dot4_i32_i8 ..., 0`), opaque to
the scheduler, which the old MoE module did not use. The MoE module now compiles with
`-DOCAK_SDOT4_ZERO_BUILTIN`: Xing IQ3_XXS prefill 158 -> 224 tok/s (above the old 201), Inkling 100 -> 138,
decode unchanged. The same switch on the dense / IQ matmuls did not help (minicpm5, Qwen3.5-4B, LFM2.5
within noise), so they keep the asm form. `-ffast-math` on the MoE module was worth only 0.5%.

### Greedy text of a spill-to-host MoE depends on free VRAM (Dec 2026)

Qwen3-30B-A3B on the 12 GB card gave several different greedy continuations over repeated runs. Not a kernel race: with `OCAK_N_CPU_MOE` pinned the text is identical on every run (N = 26 three times, 25 twice, 27 twice) and each N gives its own text (first difference at char ~140-150 of ~520 between N = 0, 12 and 26). The default N is derived from the free VRAM at load (`choose_n_cpu_moe`), which varies when the previous process's VRAM is still being released; layers whose experts run on the host round differently from the device kernels. `OCAK_EXPERT_CACHE=0` and the early-submit split are not involved (checked). Pin `OCAK_N_CPU_MOE` when comparing outputs.

## Open ideas (not tried yet)

- MTP prompt warmup still downloads all prompt hidden states (one ~10 MB read) before the
  batched warmup; reading the last 255 rows from the GPU buffer directly would save a few ms.

- Prefill: the dqi8 unpackers (qmm_q8 loader) still use single-byte scale loads (Q3_K, Q4_K,
  IQ1_M); the prefill loop is issue-bound, so the gain is likely small.
- Decode: block-level `dqi32` for Q8_0 / NVFP4 / IQ4_NL (Inkling's formats).
- Prefill: the per-256 opt-in still converts every block's int32 dot to float; accumulating
  ia * integer weight sub-scale in int32 needs a 24-bit multiply ACO only emits when it can prove
  the operand ranges (otherwise quarter-rate `v_mul_lo_u32`).
- MLA prefill attention is still the largest share of Xing's long-prompt prefill (66% at 15.7k
  tokens before the FDOT2 kernel); the value accumulation (2 v_fma_mix per pair per row) is now
  the bigger half.

## `ocak-hip` Audit Baseline & Results (Nov 2026)

### Phase 0 Baseline (`6b60450`, RX 6700 XT / `gfx1031`, `--prompt-tokens 512 --decode-tokens 64 --backend hip`)

- `cargo test --release -p ocak-hip`: 8 passed, 0 failed, 2 ignored (0.28s)
- `ci/mtp_lossless.sh hip` on `RVN-IQ2_S-mtp.gguf`:
  - prompt 0: **FAIL** (`mtp: 68/127`, first diverges at line 15: `"Of endless, deep, and silent grace."` vs `"Of ocean's deep, eternal grace."`)
  - prompt 1: ok (`mtp: 104/108`)
  - prompt 2: **FAIL** (`mtp: 87/136`, first diverges at line 8: `"rect entry is returned."` vs `"rect data is returned despite the collision."`)

| Model | Arch | Size | Load (ms) | Prefill (tok/s) | Decode (tok/s) | MTP |
|---|---|---:|---:|---:|---:|---|
| minicpm5-2b-abliterated-Q4_K_M | llama | 1.45 GiB | 870 | 2363.3 | 132.4 | - |
| LFM3-1.7B-AD-Q6_K | lfm3 | 1.48 GiB | 1017 | 3683.8 | 155.0 | - |
| LFM2.5-2.6B-Q4_K_M | lfm2 | 1.56 GiB | 967 | 2794.9 | 152.3 | - |
| Qwen3.5-4B-Q4_K_M | qwen35 | 2.55 GiB | 1598 | 1817.6 | 91.6 | - |
| Qwopus3.5-9B-coder-Exp-Q4_K_M | qwen35 | 5.24 GiB | 3840 | 998.6 | 57.0 | - |
| Ornith-1.5-9B-Q4_K_M | qwen35 | 5.38 GiB | 4166 | 948.4 | 62.5 | 41/42 (98%) |
| Qwen3.8-27B-UD-IQ2_S | qwen35 | 7.80 GiB | 5613 | 302.4 | 31.1 | - |
| RVN-IQ2_S-mtp | qwen35 | 9.14 GiB | 5761 | 287.6 | 45.0 | 42/42 (100%) |
| Qwen3.8-27B.i1-Q2_K | qwen35 | 10.12 GiB | 6918 | 289.2 | 27.6 | - |
| Xing4.0-29B-A4B-IQ3_XXS | xing4_0 | 10.79 GiB | 13198 | 177.3 | 20.9 | - |
| Xing4.0-29B-A4B-IQ3_M | xing4_0 | 12.92 GiB | 16265 | 180.1 | 19.5 | - |
| Inkling-2-Mini-UD-Q4_K_XL | inkling2_loop | 16.42 GiB | 41959 | 129.2 | 15.1 | - |

### Post-Audit Results (Phases 1–4)

- **Phase 1 (Safety & correctness)**: bounded `moe_group_u32` writes & validated `cap`/buffer sizes; fixed dropped tails on fused Q8 kernels (`swiglu_q8`, `shortconv_step_q8`, `mul_sigmoid_q8`, `mul_head_sigmoid_q8`, `rms_norm_q8`, `add_rms_norm_q8`, `post_rms_add_rms_norm_q8`); added wrapper geometry validation (`head_dim`, `conv`, `n_rel`, `group_size`, `k % block_elems`, `beta`); RAII graph ownership + process-wide `CAPTURE_LOCK` (removed test-only `GPU_TEST_LOCK`); JIT cache v2 with magic/len/SHA-256 validation and atomic unique temp files; strict device query error propagation & `gfx_arch` validation; bit-level NaN policy for `argmax` and `moe_topk_f32`.
- **Phase 2 (HIP MTP losslessness — checked by `ci/gpu_check.sh`; was blocking in the former GPU CI)**:
  - Root causes: (1) decode used 8-way split-K attention (`attention_split_f16_meta`) while MTP verify used single-pass tiled `attention_prefill_f16`; (2) unconditional `-ffast-math` in `rtc.rs` caused different FP contraction/reciprocal sequences between fused decode kernels and unfused verify kernels; (3) `-ffp-contract=fast` contracted `x0 * c - x1 * s` differently in LDS-hoisted vs fused RoPE until made explicit with `__fmaf_rn`.
  - `hip_decode_matches_verify_bitwise`: **0 diffs** across `n=2..4` on both `Qwen3.5-4B-Q4_K_M` and `RVN-IQ2_S-mtp`.
  - `ci/mtp_lossless.sh hip`: **3/3 prompts pass** (`prompt 0: 46/103`, `prompt 1: 104/108`, `prompt 2: 89/134`).
- **Phase 3 (Performance, strict `-O3` default vs baseline)**:
  - `Xing4.0-29B-A4B-IQ3_XXS`: prefill `177.3 -> 200.8` (+13.3%), decode `20.9 -> 21.2` (+1.4%) from iterative parallel `moe_topk_f32` + exact-batch float/BF16 `qmv1/2/3`.
  - `LFM3-1.7B-AD-Q6_K`: decode `155.0 -> 156.4` (+0.9%), prefill `3683.8 -> 3617.4` (-1.8%).
  - `minicpm5-2b-abliterated-Q4_K_M`: prefill `2363.3 -> 2329.7` (-1.4%), decode `132.4 -> 127.8` (-3.5%, strict `-O3`).
  - `Qwen3.5-4B-Q4_K_M`: strict `-O3` `1784.3 / 87.2`; with opt-in `OCAK_HIP_FAST_MATH=1` on matmuls: `1805.6 / 90.4` (+3.7% decode, lossy for MTP).
  - `RVN-IQ2_S-mtp`: prefill `287.6 -> 253.5` (-11.9%, strict `-O3`), decode `45.0 -> 43.1` (-4.2%, now 100% lossless with MTP).
  - `Inkling-2-Mini-UD-Q4_K_XL`: prefill `129.2 -> 116.8` (-9.6%, strict `-O3`), decode `15.1 -> 15.1`.
  - **Audit item rejected as unsafe**: removing the barrier in `inkling_conv_f32` (`moe_ops.rs:1746`) is **invalid** — warps `tl=1..7` read global `hist` before warp `tl=0` overwrites `hist[ho + k] = last[k]` when `n_tok > 1 && n_conv > 2`. Kept as explicit `__syncthreads()` while upgrading all true LDS-only barriers in `moe_ops.rs` to `lds_barrier()` (`s_waitcnt lgkmcnt(0); s_barrier`).
  - **Audit items already present / unused**: `HipIqKernels` already had exact-batch `qmv1/2/3`; `attention_f16` (`dense_ops.rs:1139`) is unused by all production executors (only `attention_split_f16_meta` and `attention_prefill_f16` are used, both already LDS-staged).
- **Phase 4 (Maintainability)**: unified `prelude.rs` (`HIP_PRELUDE` + 23-format `HIP_DEQUANT_ELEM` + `compute_split_k`), eliminating ~700 lines of duplicated HIP C++ and fixing missing IQ1/IQ2/IQ3_XXS dequant cases in `dense_ops.rs`; zero clippy warnings in `ocak-hip`; updated `README.md`.

## HIP on RDNA3 / RDNA4 (compile-checked, not run)
The original kernel source failed HIPRTC on gfx1100 (`__builtin_amdgcn_sdot4 needs target feature dot1-insts`) and on
gfx1201 (the `s_barrier` inline asm is not supported). `prelude::portable_for_rdna3` now rewrites those pieces (byte-wise
dot product, `__syncthreads` barrier) when the device is gfx11 or gfx12; all five kernel modules compile for gfx1100 and
gfx1201. It has not been run on that hardware, so performance and numerics there are unverified.
It is a source substitution and not an `#if` in the prelude on purpose: any change to the shared prelude text, even
15 comment lines, cost RDNA2 dense decode 1.7% (110.2 -> 108.3 tok/s on Qwen3-4B). Keep RDNA2 source byte-identical.
