# Qwen4-35B-A3B — MoE chat/vision server (llama.cpp, 2×T4)

© 2026 CL-Andro / Mohammad Zaid — All Rights Reserved.

[← back to Remote GPU Servers](../README.md)

Serves **`Qwen/Qwen4-35B-A3B`** — a 35B-total / ~3B-active sparse MoE — from
**`unsloth/Qwen4-35B-A3B-GGUF`** with **llama.cpp `b13045`**, the first build
that carries `LLM_ARCH_QWEN4EXP`. The default quant is the two-shard
**UD-IQ2_XXS** (11.88 + 11.52 = **23.40 GB**), the largest Qwen4 quant that
leaves room for a **256k** KV cache inside Kaggle's 2 × 16 GB T4 (native
window is 1M; see [Context math](#context-math-why-not-1m)).

## What fits where

| Quant (2 shards) | Size | 2×T4 (32 GB) | Notes |
| --- | --- | --- | --- |
| `UD-IQ1_S` | 21.27 GB | ✅ | works, visibly lossier |
| **`UD-IQ2_XXS`** | **23.40 GB** | ✅ **default** | best size/quality for 32 GB |
| `UD-IQ2_XS` | 24.47 GB | ⚠️ | tight with 32k KV |
| `UD-IQ2_M` | 26.61 GB | ⚠️ | drop context to ~16k |
| `UD-IQ3_S` | 29.81 GB | ❌ | no VRAM left for KV cache |
| `UD-Q4_K_XL` | 36.24 GB | ❌ | needs 48 GB+ |
| `Q8_0` | 59.99 GB | ❌ | |

The notebook downloads **both shards**. llama.cpp only needs the first one on
the command line (`-m ...-00001-of-00002.gguf`) and auto-loads the sibling;
`__EXTRA_MODEL_FILES__` in `kernel_config.py` tells the download cell to fetch
it.

## Runtime

| Setting | Value |
| --- | --- |
| Context | **262 144 tokens** (256k), native 1 048 576 |
| KV cache | `q8_0` K + V (required for the 256k window on 32 GB) |
| GPU layers | 99 (all), split mode `layer`, tensor split 1,1 |
| Batch / ubatch | 512 / 512 |
| Vision | optional `mmproj-F16.gguf` (0.90 GB) auto-attached |
| Build | `ggml-org/llama.cpp` `b13045` (CUDA 12.8 wheels) |

If you want a longer window with this quant, quantize the cache
(`-ctk q8_0 -ctv q8_0`) **and** set `__FLASH_ATTN__: "on"` — quantized V
requires flash attention. That is the default now: 256k at `q8_0` needs
~4.3 GB of KV cache, ~2.1 GB of it on card 0, which is the card with only
~2.7 GiB free after the weights + projector.

### Context math (why not 1M)

`qwen4exp.context_length` is **1 048 576**, but only **10 of the 41 blocks**
are full attention (`full_attention_interval = 4`); the other 31 are recurrent
with a constant-size state. Per full-attention block and token the cache holds
`2 KV heads × (256 K + 256 V) = 1024` elements, plus the QSA indexer key
(`4 × 128`, mirrored) — about **1 536 elements per token across all 10
layers**.

| KV dtype | Attention cache @1M | Indexer @1M | Total @1M |
| --- | --- | --- | --- |
| f16 | 20.5 GB | 10.2 GB | **30.7 GB** |
| q8_0 | 10.9 GB | 5.4 GB | **16.3 GB** |
| q4_0 | 5.8 GB | 2.9 GB | **8.7 GB** |

The weights alone are 23.4 GB, and a live 32k run showed **2.7 GiB free on
card 0 / 7.8 GiB on card 1** (the layer split is 21/20 and card 0 also holds
the 0.9 GB projector). 256k at q8_0 costs ~4.3 GB of KV (≈2.1 GB on card 0)
and fits; 512k costs ~8.6 GB and OOMs. So 1M needs ≥ 48 GB of VRAM at q8_0 —
even q4_0 plus `UD-IQ1_S` (21.3 GB) leaves no room for compute buffers.

To run 1M on a bigger box, keep this project's file but set
`__CTX__: "1048576"` and serve with `-ctk q8_0 -ctv q8_0 -fa on`
(24 GB+ per card / 48 GB total).

## Why not the Scream-P100 `q35` engine?

`Scream-P100` ships a hand-written CUDA engine (`q35` / `q4e`) that is much
faster than llama.cpp, but it is built for **two Tesla P100 (sm_60) with
64 GB of host RAM**, and its smallest documented tier still needs 2 cards:

- 2 × P100 + 64 GB RAM → full engine, 256k context.
- 30 GB RAM → only with `UD-IQ4_XS`, `--ctx 262144`, `FNX_ARENA=0`,
  `FNX_EXPERT_RAM_GIB=off` — and still 2 cards.

Kaggle's GPU shape here is **2 × T4 = 32 GB VRAM / ~30 GB RAM, sm_75**, so the
P100 engine is not usable. See [`docs/SCREAM-P100.md`](../docs/SCREAM-P100.md)
for the full engine/model matrix. The clone lives at the repo root as
`Scream-P100/` (git-ignored) if you want to build it on real P100 hardware.

## Quick start

```bash
./ctr.sh push                                # push notebook to Kaggle
../bin/cluster qwen4-35b-a3b up              # wait for the tunnel URL
../bin/cluster qwen4-35b-a3b chat "Explain MoE routing in one paragraph."
../bin/cluster qwen4-35b-a3b test            # health + models
../bin/cluster qwen4-35b-a3b stop
```

## Tuning

- `__MODEL_FILE__` / `__EXTRA_MODEL_FILES__` — swap the quant pair together.
- `__CTX__` (262144) — 256k is the largest window that fits with this quant;
  1M needs 48 GB+ (see Context math above).
- `__MMPROJ_FILE__` — set to `""` to skip the vision projector (~1 GB saved).
- **MTP:** the quant ships one NextN layer (`qwen4exp.nextn_predict_layers=1`,
  `blk.40.nextn.*` tensors verified in shard 1). Add
  `--spec-type draft-mtp` to `__EXTRA_ARGS__` to use it as a built-in
  speculative drafter (llama.cpp sets `load_mtp` from that flag). It is left
  off by default so the first bring-up is as boring as possible.
- `__EXTRA_ARGS__` — anything else llama-server accepts.
