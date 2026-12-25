# Loyal Puli 1.5 30B — Ternary Muse Glimmer 1.5 server (llama.cpp, 2×T4)

[← back to Remote GPU Servers](../README.md)

Serves **`LoyalAI/Loyal-Puli-1.5-30B`** — Loyal AI's ternary build of Meta's
**Muse Glimmer 1.5 30B** (27.85B params, 131K context, thinking + tool calls,
text only) — from **`LoyalAI/Loyal-Puli-1.5-30B-GGUF`** with **llama.cpp
`b13468`** (a published prebuilt with `muse-glimmer` support; the model card
tested `b13449`, whose GitHub release was not published).

The default quant is **`Q4_K_M`** (16.94 GB), leaving ~12 GB of the 32 GB
T4-pair for the 131K-token `q8_0` KV cache and compute buffers.

## What fits where

| Quant | Size | 2×T4 (32 GB) | Notes |
| --- | ---: | --- | --- |
| `TQ1_G` (packed ternary) | 7.6 GB | ❌ | Needs patched llama.cpp; patch has CPU + Apple Metal kernels only (no CUDA) |
| **`Q4_K_M`** | **16.94 GB** | ✅ **default** | Best fit for 2×T4 with 131K context |
| `Q5_K_M` | 19.81 GB | ⚠️ | Tight with 131K KV; lower `__CTX__` if trying |
| `Q6_K` | 22.87 GB | ❌ | Too tight with KV on 32 GB |
| `Q8_0` | 29.61 GB | ❌ | Needs 48 GB+ with KV |

The standard GGUFs store the weights unrotated as ordinary GGUF tensors, so
they run on stock llama.cpp with `muse-glimmer` support. The packed `TQ1_G`
stays at 7.6 GB (99.4% top-token match) but requires `llama.cpp-puli-tq1g.patch`
and has no CUDA kernels, so it cannot run on Tesla T4.

## Runtime

| Setting | Value |
| --- | --- |
| Context | **131,072 tokens** (model max) |
| KV cache | `q8_0` K + V (flash attention required, `-fa on`) |
| GPU layers | 99 (all), split mode `layer`, tensor split `1,1` |
| Batch / ubatch | 512 / 512 |
| Sampling | temp `1.0`, top-p `0.95`, top-k `64` (Puli's defaults) |
| Build | `ggml-org/llama.cpp` `b13468` (CUDA 12.8 prebuilt) |
| Vision / drafter | None (text-only; Puli has no mmproj or DFlash drafter) |

## Reasoning effort & tool calls

Puli 1.5 thinks before answering and calls tools through its built-in chat
template (`--jinja`, enabled automatically). `reasoning_effort` accepts
`low`, `medium`, `high` and `xhigh` (default `xhigh`):

```json
{
  "model": "puli-1.5-30b",
  "messages": [{"role": "user", "content": "What is the capital of Australia? One word."}],
  "chat_template_kwargs": {"reasoning_effort": "low"}
}
```

The reply puts thinking in `reasoning_content`, the answer in `content`, and
tool calls in `tool_calls`. Use `--no-think` / low effort for quick Q&A, high
for multi-step tool use.

## Quick start

```bash
./ctr.sh push                           # push notebook to Kaggle
../bin/cluster puli-1.5-30b up          # wait for the tunnel URL
../bin/cluster puli-1.5-30b health
../bin/cluster puli-1.5-30b test
../bin/cluster puli-1.5-30b chat --temperature 1.0 "What is 17 * 23?"
../bin/cluster puli-1.5-30b agent       # opencode agent
../bin/cluster puli-1.5-30b stop
```

Manual interactive notebook workflow: start the notebook from Kaggle UI, keep
the keep-alive cell running, then:

```bash
./bin/cluster puli-1.5-30b url https://<name>.trycloudflare.com
./bin/cluster puli-1.5-30b agent
```

## Tuning

- `__MODEL_FILE__` / `__MODEL_SIZE_GB__` — swap quant tier (keep `Q4_K_M` for full 131K context on 2×T4).
- `__CTX__` — lower to 65,536 or 32,768 only if a larger quant or extra headroom is needed.
- `__EXTRA_ARGS__` — adjust sampling (`--temp`, `--top-p`, `--top-k`) or add `--reasoning on` etc.
- The `Q4_K_M` file is 16.9 GB decimal; download + llama.cpp startup takes a few minutes on Kaggle.

## License note

Loyal's modifications are under the **No Anthropic License v1.0 (NAL)**.
Anthropic and its subsidiaries may not use these files, and nobody may use
them or their outputs to train, evaluate or improve Anthropic's products
(including Claude and Claude Code). The base Muse Glimmer 1.5 30B remains
Apache-2.0. The original release asks to display **Powered by Loyal Puli 1.5
by [Loyal](https://loyal.ai)**.
