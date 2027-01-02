# Qwen4 on HIP

Qwen4-35B-A3B runs natively on AMD cards through HIP (ROCm): `--backend hip`. Most of it is the work of sdav142, whose
[work log](history/qwen4-hip-log.md) has every step with its measurements. It is experimental, and Vulkan, the default, writes answers faster.

- **Works**: any context length, the sparse-attention indexer, drafts with the model's own MTP head, experts split between VRAM and
  host memory with a cache in VRAM, tool calls. The drafts do not change the text.
- **Does not**: pictures, and experts read from the SSD.
- **Made for** the RX 6700 XT 12 GB with 32 GB of RAM (`gfx1031`; some cards need `HSA_OVERRIDE_GFX_VERSION=10.3.0` for ROCm), with the files
  UD-IQ4_XS and GSQ-RCO IQ3_XXS. On RDNA1 cards HIP can give wrong replies (issue #172).

## Speed

RX 6700 XT, `ocak bench --backend hip`, drafts on, in tokens per second:

| File | Prompt, 512 tokens | Answer |
| :--- | ---: | ---: |
| GSQ-RCO IQ3_XXS (25.2 GiB) | 1170-1200 | 68-96 |
| UD-IQ4_XS (29.8 GiB) | 1000-1030 | 50-70 |

Measured on 2027-01-02, three runs each with a desktop and a browser open; the very first run with UD-IQ4_XS read the prompt at 550.

The speed depends on the VRAM that is free when the model loads and on whether the file is in the page cache. The work log measured about 1300 tok/s on a
6200-token prompt with both files, as fast as Vulkan.

## Settings

The defaults are the fastest that were found. [CONFIGURATION.md](CONFIGURATION.md#hip-backend) has the settings of the HIP backend. These are for Qwen4 alone.

Memory:

| Variable | Default | Meaning |
| :--- | :--- | :--- |
| `OCAK_QWEN4_BATCH_MAX` | 1024 | Tokens per prompt chunk (64-2048). Larger chunks take VRAM from the experts. |
| `OCAK_QWEN4_EXPERT_CACHE_MB` | by free VRAM | Size of the expert cache. |
| `OCAK_QWEN4_KV_Q8=0\|1` | 8 bits above 2048 tokens of context | KV cache in 32-bit floats (`0`) or 8 bits (`1`). |
| `OCAK_QWEN4_KV_BASE` | 5120 | Tokens the KV cache has room for at first; it grows on demand. `0`: no KV cache on the GPU. |
| `OCAK_QWEN4_KV_GROW=0` | on | Do not grow it. |
| `OCAK_QWEN4_SHRINK=0` | on | Do not shrink it again after a long request. |
| `OCAK_QWEN4_IDLE_SHRINK_MS` | 30000 | How long after a long request it shrinks. |
| `OCAK_QWEN4_KV_RESERVE_MB` | 512 | VRAM to keep free when it grows. |
| `OCAK_QWEN4_NO_STAGE=1`, `OCAK_QWEN4_STAGE_MIN=N` | from 64 tokens | Prompts copy experts from host memory to VRAM first: never, or from N tokens on. |

May change the wording of replies:

| Variable | Meaning |
| :--- | :--- |
| `OCAK_HIP_PREFILL_BLAS=1` | Unquantized matrices of prompts through rocBLAS. |
| `OCAK_HIP_QMV_BF16_WG=1` | A wider kernel for BF16 matrices. |
| `OCAK_QWEN4_GDN_CHUNK=1` | Another kernel for the DeltaNet layers of prompts, slower in the last measurements. |
| `OCAK_QWEN4_DENSE=1` | Dense attention on long contexts too, for diagnosis. |

To find a fault, each of these goes back to the plain way of doing one thing: `OCAK_QWEN4_RES_DEV=0`, `OCAK_QWEN4_BATCH_DEV=0`,
`OCAK_QWEN4_HIP_GRAPH=0`, `OCAK_QWEN4_DECODE_FUSE=0`, `OCAK_QWEN4_CACHE_OVERLAP=0`, `OCAK_QWEN4_VERIFY_BATCH=0`, `OCAK_QWEN4_MTP_DEV=0`,
`OCAK_QWEN4_QMV_SW=0`, `OCAK_QWEN4_GPU_HEAD=0`, `OCAK_HIP_QMMG_X2=0`, `OCAK_HIP_QMMG_GATE=0`, `OCAK_HIP_QMM_FLOAT_TILED=0`.
`OCAK_HIP_PROFILE=1` prints the time per kernel, with `OCAK_HIP_PROFILE_BATCH=1` also for checking drafts in batches.

## Before changing it

`cargo test --release -p ocak-hip` compares the kernels with their plain versions. Two examples of `ocak-engine` check a model:

```bash
cargo run --release -p ocak-engine --example qwen4_hip_parity -- model.gguf      # the same text as on Vulkan
cargo run --release -p ocak-engine --example qwen4_hip_mtp_check -- model.gguf   # the same logits with drafts
```

Write new results into the [work log](history/qwen4-hip-log.md).
