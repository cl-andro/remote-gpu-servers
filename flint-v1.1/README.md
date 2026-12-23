# Flint 1.1 — Recursive coding-agent MoE server (llama.cpp, 2×T4)

© 2026 CL-Andro / Mohammad Zaid — All Rights Reserved.

[← back to Remote GPU Servers](../README.md)

Serves **`RecursiveSI/flint-v1.1`** — Recursive's 39.8B-parameter
mixture-of-experts model for coding agents, with **~2.5B active parameters**
per token, optional model-decided reasoning, multi-turn tool use, and a
documented **262,144-token** context. It is served from
**`Xylolabs/flint-v1.1-GGUF`** (IQ4_XS) with **llama.cpp `b13640`** (`flint`
architecture).

Flint 1.1 is text-only, Apache 2.0, and reports **91.5% SWE-bench Pro v2**,
**76.6% SWE-bench Verified**, **64.5% Terminal-Bench 2.1**, **66.8%
MCP-Atlas** and **96.2% IFEval**.

## Architecture

| Property | Value |
| --- | --- |
| Architecture | `FlintForCausalLM` (`flint`) |
| Total params | 39.8B (~2.5B active, including output head) |
| Layers | 49: 2 dense + 47 MoE |
| Routed experts | 256 per MoE layer, top-6 active + shared expert |
| Attention | 32 Q / 4 KV heads, head_dim 128 |
| Attention pattern | 35 sliding-window (513-token) + 14 full-attention layers |
| Position encoding | RoPE on sliding-window layers; no RoPE on full layers |
| Norm / sinks | Per-head QK RMSNorm + learned per-head attention sinks |
| Hidden size | 2,048 |
| Vocabulary | 150,144 |
| Documented context | **262,144 tokens** (prompt + output) |
| Modality | Text only |
| License | Apache 2.0 |

Flint 1.1 uses the same pretrained base as Flint, with a new post-training
pass focused on coding-agent reliability across harnesses.

## What fits where

| Quant (single file) | Size | 2×T4 (32 GB) | Notes |
| --- | --- | --- | --- |
| `Q2_K` | 14.65 GB | ✅ | 2-bit fallback; highest KL |
| `Q3_K_M` | 19.10 GB | ✅ | 3-bit, fits 256k q8_0 KV |
| **`IQ4_XS`** | **21.32 GB** | ✅ **default** | 4-bit imatrix, best quality/size fit at 256k |
| `Q4_K_S` | 22.69 GB | ⚠️ | Fits at ≤128k with q8_0 KV |
| `Q4_K_M` | 24.17 GB | ⚠️ | ~32–64k context on 32 GB; too tight for 256k |
| `Q5_K_M` | 28.31 GB | ❌ | No headroom for KV + buffers |
| `Q6_K` | 32.72 GB | ❌ | Needs 48 GB+ |
| `Q8_0` | 42.35 GB | ❌ | Needs 64 GB+ |

Xylolabs' measured WikiText-2 KL (vs. BF16) illustrates the ladder:
`Q2_K` 2.716, `Q3_K_M` 1.049, `IQ4_XS` 0.891, `Q4_K_S` 0.753, `Q4_K_M`
0.713, `Q5_K_M` 0.478, `Q6_K` 0.384, `Q8_0` 0.267.

Other GGUFs: `unsloth/flint-v1.1-GGUF` (`UD-Q3_K_XL` 18.54 GB,
`UD-Q4_K_XL` 25.11 GB) and `ggml-org/Flint-v1.1-GGUF` (`Q4_K_M` 23.39 GB).

## Runtime

| Setting | Value |
| --- | --- |
| Context | **262,144 tokens** (full documented window) |
| KV cache | q8_0 K + V (~3.7 GiB at 256k) |
| Flash attention | `on` (required for quantized KV) |
| GPU layers | 99 (all), split mode `layer`, tensor split `1,1` |
| Batch / ubatch | 512 / 512 |
| Build | `ggml-org/llama.cpp` `b13640` |

### Context math

Only **14 of the 49 layers** keep an unbounded KV cache; the other 35 are
sliding-window layers with a 513-token window.

```
14 full layers × 4 KV heads × 128 head_dim × (K + V) × 2 bytes (f16)
= 28,672 bytes/token = 28 KiB/token
```

| Context | f16 KV | q8_0 KV | With IQ4_XS weights (q8_0 KV) |
| --- | --- | --- | --- |
| 32k | ~0.9 GiB | ~0.5 GiB | ~20.3 GiB |
| 64k | ~1.8 GiB | ~0.9 GiB | ~20.8 GiB |
| 128k | ~3.5 GiB | ~1.9 GiB | ~21.7 GiB |
| **256k** | ~7.0 GiB | **~3.7 GiB** | **~23.6 GiB** (default) |

The 35 sliding-window layers keep only the last 513 tokens, costing roughly
35 MiB per request at f16 — negligible beside the full-attention cache. With
IQ4_XS weights and 256k q8_0 KV, about 5 GiB remains on 2×T4 for compute
buffers and CUDA overhead. For more headroom, drop context to 131k or switch
to `Q3_K_M`.

## Reasoning, sampling & tools

Flint decides per turn whether to reason. When it does, the trace is wrapped
in a think block and returned as `reasoning_content`; it counts toward the
output budget. Recursive recommends budgeting **at least 32,768 tokens** for
hard problems and preserving `reasoning_content` in assistant history.

Because the chat template ignores `thinking` / `enable_thinking`, the
cluster client's `--no-think` flag has **no effect** on Flint (the model
chooses). Recommended sampling is `temperature=1.0`, `top_p=0.95`,
`top_k=20`:

```bash
../bin/cluster flint-v1.1 chat --temperature 1.0 "Write a Python function that merges overlapping intervals."
../bin/cluster flint-v1.1 chat --temperature 1.0 --max-tokens 32768 "Find the bug in this function..."
```

Tool calls use Flint's XML `<tool_call>…<arg_key>…<arg_value>…</tool_call>`
format rendered by its chat template with `--jinja`. Upstream llama.cpp
`b13640` does **not** yet have a dedicated Flint tool-call parser/grammar
(PR #32107 is open), so structured `tool_calls` may be less reliable than
with the SGLang `flint` parser; plain chat and reasoning work through
llama-server. For strict grammar-constrained agent tooling, prefer SGLang's
Flint serving kit.

## Quick start

```bash
./ctr.sh push                                   # push notebook to Kaggle
../bin/cluster flint-v1.1 up                    # wait for the tunnel URL
../bin/cluster flint-v1.1 chat "Who are you?"
../bin/cluster flint-v1.1 test                  # health + models
../bin/cluster flint-v1.1 stop
```

## Tuning

- `__MODEL_FILE__` — swap quant: `flint-v1.1-Q4_K_M.gguf` for higher quality
  at shorter context, or `flint-v1.1-Q3_K_M.gguf` for more headroom.
- `__CTX__` (262144) — lower to `131072` if you want extra safety margin on
  the 21.32 GB IQ4_XS quant; raise only if you switch to a smaller quant.
- `__EXTRA_ARGS__` — add sampling controls such as `--top-k 20` (top_k 20 is
  the author recommendation; llama-server defaults may differ).
- **Sampling head note**: The cluster client defaults to `temperature 0.6`;
  pass `--temperature 1.0` to match Recursive's evaluation settings.
- **No speculative drafter** is bundled with this project; there is no
  matching llama.cpp draft to wire here.
