# Nemotron-Labs-Cascade-3-30B-A3B — Hybrid Mamba/MoE coding & tool-use server (llama.cpp, 2×T4)

© 2026 CL-Andro / Mohammad Zaid — All Rights Reserved.

[← back to Remote GPU Servers](../README.md)

Serves **`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`** — NVIDIA's 31.6B-parameter
hybrid MoE with **~3B active parameters**, tuned for agentic coding, terminal
use, tool calling and reasoning — from
**`netprojects/Nemotron-Labs-Cascade-3-30B-A3B-GGUF`** with **llama.cpp
`b13045`** (`nemotron_h_moe` architecture).

The default quant is the single-file **LayerFit-IQ4_NL** (17.98 GB), built from
the BF16 weights with an importance matrix. It leaves more than 10 GB of VRAM
free on Kaggle's 2 × 16 GB T4 for attention KV cache and compute buffers.

## Architecture

| Property | Value |
| --- | --- |
| Architecture | `NemotronHForCausalLM` (`nemotron_h_moe`) |
| Total params | 31,577,937,344 (~30B) |
| Activated params | ~3B per token |
| Layers | 52: 23 Mamba-2, 23 MoE, 6 full attention |
| Routed experts | 128 per MoE layer, top-6 selected + 1 shared |
| Hidden size | 2,688 |
| Attention heads / KV heads | 32 / 2 (head_dim 128) |
| Vocabulary | 131,072 |
| Native context | **1,048,576 tokens** (1M) |
| Modality | Text only (no vision projector) |
| License | OpenMDW 1.1 |

The model is post-trained from `NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16` with
Cascade RL and multi-domain on-policy distillation. It ships a ChatML-style
chat template with thinking mode **enabled by default**, and tool calls use the
`qwen3_coder` XML format (handled by llama.cpp `--jinja`).

## What fits where

| Quant (single file) | Size | 2×T4 (32 GB) | Notes |
| --- | --- | --- | --- |
| `LayerFit-Q2_0` | 9.72 GB | ✅ | 2-bit experts, low-memory fallback (needs b11960+) |
| `LayerFit-Q2_0_M` | 13.85 GB | ✅ | mixed Q2_0/IQ4_NL experts (needs b11960+) |
| **`LayerFit-IQ4_NL`** | **17.98 GB** | ✅ **default** | Best quality/size for 32 GB (LayerFit rounding) |
| `IQ4_NL` | 17.98 GB | ✅ | Same layout without LayerFit rounding |
| `LayerFit-Q4_K_XL` | 22.83 GB | ⚠️ | Higher quality; tight — use q8_0 KV and keep ctx ≤ 64k |
| `Q5_K_M` | 26.04 GB | ❌ | No room for KV + compute buffers on 32 GB |
| `Q8_0` | 33.59 GB | ❌ | Needs 48 GB+ VRAM |

> In this architecture the expert/attention input widths (2688, 1856, 3712)
> are not multiples of 256, so llama.cpp stores those tensors in its 32-wide
> formats (`IQ4_NL`, `Q4_0`, `Q5_0`, `Q8_0`) instead of K-quants — that is why
> the `IQ4_NL` and `LayerFit-IQ4_NL` builds are the natural fit here.

## Runtime

| Setting | Value |
| --- | --- |
| Context | **262,144 tokens** (256k), native 1,048,576 |
| KV cache | f16 K + V (~1.5 GiB at 256k) |
| Flash attention | `on` |
| GPU layers | 99 (all), split mode `layer`, tensor split `1,1` |
| Batch / ubatch | 512 / 512 |
| Build | `ggml-org/llama.cpp` `b13045` |

### Context math (why 256k is the safe default)

Only **6 of the 52 layers** hold a growing KV cache; the 23 Mamba-2 layers keep
a constant-size recurrent state per sequence. Per token, the attention cache is:

```
6 layers × 2 KV heads × 128 head_dim × (K + V) × 2 bytes (f16)
= 6,144 bytes/token ≈ 6 KiB/token
```

| Context | f16 KV (fits, ~1.5 GiB @256k) | q8_0 KV |
| --- | --- | --- |
| 32k | ~192 MiB | ~102 MiB |
| **256k** | **~1.5 GiB** | **~0.8 GiB** |
| 512k | ~3.0 GiB | ~1.6 GiB |
| 1M | ~6.0 GiB | ~3.2 GiB |

With 17.98 GB of weights, 256k at f16 KV fits with ~10 GB headroom on 2 × T4.
The native 1M window is reachable by setting `__CTX__=1048576` and quantizing
the cache (`-ctk q8_0 -ctv q8_0`, keeping `__FLASH_ATTN__=on`), at the cost of
long-prompt prefill time on T4s. Flash attention is required for both the
quantized KV cache and for avoiding the full `n_kv × n_tokens` attention-score
matrix at long contexts.

## Reasoning & tool calls

Thinking mode is on by default: replies open with a reasoning trace terminated
by the closing think marker, followed by the final answer. Use the cluster client with `--no-think`
(injects `chat_template_kwargs: {"enable_thinking": false}`) for fast instruct
responses:

```bash
../bin/cluster nemotron-labs-cascade-3-30b-a3b chat "Explain MoE routing in one paragraph."
../bin/cluster nemotron-labs-cascade-3-30b-a3b chat --no-think "Reply with exactly: HELLO"
```

Raw requests can pass `"chat_template_kwargs": {"enable_thinking": false}` in
the request body. Sampling defaults from NVIDIA are `temperature=1.0`,
`top_p=0.95` (llama.cpp defaults are fine; set them explicitly for agents).
Tool calls use the `qwen3_coder` XML format through llama.cpp's `--jinja`
chat-template parser, which the shared cells enable automatically.

## Quick start

```bash
./ctr.sh push                                     # push notebook to Kaggle
../bin/cluster nemotron-labs-cascade-3-30b-a3b up  # wait for the tunnel URL
../bin/cluster nemotron-labs-cascade-3-30b-a3b chat "Explain MoE routing in one paragraph."
../bin/cluster nemotron-labs-cascade-3-30b-a3b test  # health + models
../bin/cluster nemotron-labs-cascade-3-30b-a3b stop
```

## Tuning

- `__MODEL_FILE__` — swap the quant (single file; pair with `__MODEL_SIZE_GB__`).
- `__CTX__` (262144) — 256k fits comfortably; 1M fits with `-ctk q8_0 -ctv q8_0`
  added to `__EXTRA_ARGS__`.
- `__EXTRA_ARGS__` — anything else llama-server accepts (e.g. `-ctk q8_0 -ctv q8_0`).
- `__LLAMA_BUILD__` — pin to a build that carries `nemotron_h_moe` (b12676+;
  `b13045` is the validated default here).
- **No speculative drafter is bundled** in this repo; leave `__DRAFT_FILE__`
  empty unless you supply a matching MTP/draft model.
