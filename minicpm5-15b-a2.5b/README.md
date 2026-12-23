# MiniCPM5-15B-A2.5B — On-device agent MoE server (llama.cpp, 2×T4)

© 2026 CL-Andro / Mohammad Zaid — All Rights Reserved.

[← back to Remote GPU Servers](../README.md)

Serves **`openbmb/MiniCPM5-15B-A2.5B`** — OpenBMB's 15B-parameter sparse
Mixture-of-Experts built for on-device agents, with **2.5B active parameters**
per token, hybrid thinking, and a native **512k-token** context. It ships from
the official **`openbmb/MiniCPM5-15B-A2.5B-GGUF`** repository and runs on
**llama.cpp `b13640`** (`minicpm5_moe` architecture).

The default quant is the official **Q8_0** (15.97 GB single file): near-lossless
weights that still leave room for a 256k q8_0 KV cache on Kaggle's 2 × 16 GB
T4s. Swap to the official Q4_K_M (9.12 GB) if you prefer faster decoding or
more context headroom.

## Architecture

| Property | Value |
| --- | --- |
| Architecture | `MiniCPM5MoEForCausalLM` (`minicpm5_moe`) |
| Total params | 15B (~2.5B active per token) |
| Layers | 28: layer 0 dense MLP, layers 1–27 MoE |
| Routed experts | 160 per MoE layer, top-16 active + 1 shared |
| Expert FFN width | 512 (routed), 8,192 dense layer 0 |
| Hidden size | 2,048 |
| Attention | 32 Q / 2 KV heads, head_dim 128, gated attention |
| Vocabulary | 130,560 |
| Native context | **524,288 tokens** (512k) |
| Modality | Text only (English / Chinese) |
| License | Apache 2.0 |

The model is trained for on-device agent harnesses (coding, tool use and
long-context reasoning); OpenBMB reports IMO/CMO gold-level mathematical
reasoning and first place among sub-20B models on its AA-Index comparison.

## What fits where

| Quant | Size | 2×T4 (32 GB) | Notes |
| --- | --- | --- | --- |
| `BF16` | 30.03 GB | ❌ | Official full-precision weights |
| **`Q8_0`** | **15.97 GB** | ✅ **default** | Official near-lossless quant; fits 256k with q8_0 KV |
| `Q6_K` | 13.33 GB | ✅ | bartowski imatrix |
| `Q5_K_M` | 11.63 GB | ✅ | bartowski imatrix |
| `Q4_K_M` | 9.12 GB | ✅ | Official (bartowski version 9.78 GB); fast fallback |
| `Q3_K_M` | 7.51 GB | ✅ | bartowski imatrix, lower quality |
| `Q2_K` | 6.01 GB | ✅ | bartowski imatrix, tight quality loss |

The official `openbmb/MiniCPM5-15B-A2.5B-GGUF` repo ships BF16, Q8_0 and
Q4_K_M. For a full ladder, swap `__MODEL_REPO__` to
`bartowski/MiniCPM5-15B-A2.5B-GGUF` and pick a file from that repo.

> An abliterated community quant also exists at
> `AtomicChat/MiniCPM5-15B-A2.5B-Uncensored-GGUF` (Q4_K_M 9.30 GB, Q6_K
> 12.34 GB, Q8_0 15.97 GB). Point `__MODEL_REPO__` / `__MODEL_FILE__` there
> if you want a refusal-ablated variant.

## Runtime

| Setting | Value |
| --- | --- |
| Context | **262,144 tokens** (256k), native 524,288 |
| KV cache | q8_0 K + V (~3.7 GiB at 256k) |
| Flash attention | `on` (required for quantized KV) |
| GPU layers | 99 (all), split mode `layer`, tensor split `1,1` |
| Batch / ubatch | 512 / 512 |
| Sampling override | `--min-p 0` (recommended by the model authors) |
| Build | `ggml-org/llama.cpp` `b13640` |

### Context math

Every one of the 28 layers is full attention with 2 KV heads and head_dim 128:

```
28 layers × 2 KV heads × 128 head_dim × (K + V) × 2 bytes (f16)
= 28,672 bytes/token = 28 KiB/token
```

| Context | f16 KV | q8_0 KV | With Q8_0 weights (q8_0 KV) |
| --- | --- | --- | --- |
| 32k | ~0.9 GiB | ~0.5 GiB | ~15.4 GiB |
| 128k | ~3.5 GiB | ~1.9 GiB | ~16.8 GiB |
| **256k** | ~7.0 GiB | **~3.7 GiB** | **~18.6 GiB** (default) |
| 512k (native max) | ~14.0 GiB | ~7.4 GiB | ~22.3 GiB (tight, slow T4 prefill) |

With Q8_0 weights and 256k q8_0 KV, roughly 10 GiB remains on 2×T4 for compute
buffers and CUDA overhead. Use Q4_K_M weights if you want more headroom or
faster token generation.

## Reasoning, sampling & tools

Thinking mode is **enabled by default**: replies open with a reasoning trace
inside the think block, then the final answer. Disable it for low latency with
the cluster client's `--no-think` flag (injects
`chat_template_kwargs: {"enable_thinking": false}`):

```bash
../bin/cluster minicpm5-15b-a2.5b chat "Explain MoE routing in one paragraph."
../bin/cluster minicpm5-15b-a2.5b chat --no-think "Reply with exactly: HELLO"
```

Author-recommended sampling:

- Thinking: `temperature=1.0`, `top_p=0.95`, `min_p=0` (add
  `repeat_penalty=1.05` if you see repetition).
- Non-thinking: `temperature=0.7`, `top_p=0.80`, `top_k=20`, `min_p=0`,
  `presence_penalty=1.5`.

The cluster client defaults to `temperature=0.6`, so pass `--temperature 1.0`
(thinking) or `--temperature 0.7 --no-think` to match the author settings.
The server forces `--min-p 0` because llama.cpp otherwise defaults to
`min_p=0.05`, which discards low-probability tokens the model needs to break
out of repetition loops.

The server passes `--jinja` (as for every llama.cpp project here); `b13640`
automatically selects the dedicated **MiniCPM5 chat dialect** for this
template, including thinking extraction and XML tool calls
(`<function name="..."><param ...>`). The basic tool path works through
`/v1/chat/completions`, while some edge-case recovery / Codex Responses
tool-search behavior is still in open upstream PR #32746. For production
agent harnesses that need full structured tool grammar, keep that limitation
in mind.

## Quick start

```bash
./ctr.sh push                                         # push notebook to Kaggle
../bin/cluster minicpm5-15b-a2.5b up                  # wait for the tunnel URL
../bin/cluster minicpm5-15b-a2.5b chat "Who are you?"
../bin/cluster minicpm5-15b-a2.5b test                # health + models
../bin/cluster minicpm5-15b-a2.5b stop
```

## Tuning

- `__MODEL_FILE__` — swap quant (`MiniCPM5-15B-A2.5B-Q4_K_M.gguf` for speed,
  or a bartowski file after changing `__MODEL_REPO__`).
- `__CTX__` (262144) — the native max is `524288`; raise only if you accept
  slower prefill and ~7.4 GiB q8_0 KV.
- `__EXTRA_ARGS__` — add e.g. `--repeat-penalty 1.05` for creative writing,
  or adjust `-ctk`/`-ctv` (keep `__FLASH_ATTN__=on` for quantized KV).
- **DSpark draft**: OpenBMB ships an optional `MiniCPM5-15B-A2.5B-DSpark.gguf`
  (0.86 GB) for speculative decoding; this shared notebook template does not
  yet wire the `--spec-type draft-dspark` flags, so leave `__DRAFT_FILE__`
  empty unless you extend `lib/cells.py`.
