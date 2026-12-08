# Inkling-2-Mini-Caveling — GSQ/RCO quant server (llama.cpp, 2×T4)

© 2026 CL-Andro / Mohammad Zaid — All Rights Reserved.

[← back to Remote GPU Servers](../README.md)

Serves **`jimbothigpen/Inkling-2-Mini-Caveling-GSQ-RCO-GGUF`** — an
**Inkling-2-Mini** checkpoint re-quantized with GSQ (greedy sequential
quantization) and RCO (rank-correlation optimization) — using **llama.cpp
`b13045`**, which carries `LLM_ARCH_INKLING2_LOOP` for Inkling 2's looped MoE
(24 blocks, D=2304, 128 experts top-8).

The upstream model is **`caveman-so/caveling-2-mini`**. Its published
checkpoint is NVIDIA **modelopt NVFP4** (F8_E4M3 weights + U8 block scales),
which needs **Blackwell / sm_100+**; Kaggle T4 is **sm_75**, so this project
runs the GGUF conversions only and links the NVFP4 original as provenance.

## Quant ladder

| File | Size |
| --- | --- |
| `...-IQ2_S-attnQ8_0.gguf` | 9.28 GB |
| `...-Q2_K_XL-attnQ8_0.gguf` | 10.07 GB |
| **`...-IQ3_XXS-attnQ8_0.gguf`** | **10.87 GB** ← default |
| `...-IQ3_S-attnQ8_0.gguf` | 11.64 GB |

All four fit on 2 × T4 with a 32k window; the notebook pulls the default plus
the two companions below.

## Companions

| File | Size | Roles |
| --- | --- | --- |
| `mmproj-Inkling-2-Mini-Q8_0.gguf` | 0.35 GB | vision projector |
| `dspark-Inkling-2-Mini-Q8_0.gguf` | 0.50 GB | DSpark speculative drafter (~2× decode) |

Both are downloaded automatically and passed as `--mmproj` /
`--model-draft`. The sidecar declares `general.architecture = dflash` with
`dflash.has_markov_context = 1`, so the config also passes
`--spec-type draft-dspark` — auto-detection alone would pick the plain DFlash
driver and ignore the Markov head.

## Why not the Scream-P100 `ink2` engine

The `ink2` engine is 4–8× faster than llama.cpp on the same weights, but its
`gguf_min` loader accepts **only** F32/F16/BF16/I32/Q4_0/Q8_0/IQ4_NL/IQ3_XXS/
NVFP4 tensor types. `IQ3_XXS-attnQ8_0` additionally contains **Q5_K**
(`output.weight`), IQ1_S, IQ2_XXS/XS/S, IQ3_S and type42 blocks, so `ink2`
rejects this file. The plain `IQ3_XXS` naming is not enough — the header is
what matters, and it was checked directly.

For the full-speed path, use [`../inkling-2-mini-3d-coder`](../inkling-2-mini-3d-coder/)
or [`../inkling-2-mini-uncensored`](../inkling-2-mini-uncensored/), which serve
`ink2`-compatible Inkling 2 Mini GGUFs. See
[`docs/SCREAM-P100.md`](../docs/SCREAM-P100.md).

## Runtime

| Setting | Value |
| --- | --- |
| Context | 32 768 tokens |
| KV cache | `q8_0` keys + values, flash attention on |
| GPU layers | 99 (all), split mode `layer`, tensor split 1,1 |
| Batch / ubatch | 512 / 512 |
| `--no-mmap` | on (weights fully resident) |

## Quick start

```bash
./ctr.sh push
../bin/cluster inkling-2-mini-caveling up
../bin/cluster inkling-2-mini-caveling chat "Write a haiku about quantization."
../bin/cluster inkling-2-mini-caveling test
../bin/cluster inkling-2-mini-caveling stop
```

## Tuning

- `__MODEL_FILE__` — pick a different rung from the quant ladder.
- `__CTX__` (32768) — 65536 is possible at `IQ2_S`/`Q2_K_XL`.
- `__DRAFT_FILE__` — set `""` to disable DSpark (frees 0.5 GB, halves speed).
- `__FLASH_ATTN__` (`on`) — required for the `q8_0` KV cache.
