# Muse Glimmer 1.5 30B — Dense vision-language server (llama.cpp, 2×T4)

© 2026 CL-Andro / Mohammad Zaid — All Rights Reserved.

[← back to Remote GPU Servers](../README.md)

Serves **`meta-models/Muse-Glimmer-1.5-30B`** — Meta's 30B dense vision-language model with **1M+ token context**, **video input**, and **controllable reasoning effort** — from **`unsloth/Muse-Glimmer-1.5-30B-GGUF`** with **llama.cpp `b13045`** (first build with `muse-glimmer` architecture support).

The default quant is **`UD-Q4_K_XL`** (15.7 GB) with **`mmproj-Q4_K_M`** (1.66 GB) vision projector and **`dflash-Q4_K_M`** (1.88 GB) DFlash-2 speculative drafter. Total ~19.2 GB, leaving ~12.8 GB for KV cache on Kaggle's 2 × 16 GB T4.

## What fits where

| Quant (model only) | Size | 2×T4 (32 GB) | Notes |
| --- | --- | --- | --- |
| `UD-IQ2_XXS` | 10.7 GB | ✅ | 2-bit, visible quality loss |
| `UD-IQ2_XS` | 11.5 GB | ✅ | 2-bit |
| `UD-IQ2_M` | 12.3 GB | ✅ | 2-bit |
| `UD-Q2_K_XL` | 12.4 GB | ✅ | 2-bit K-quant |
| `UD-IQ3_XXS` | 13.1 GB | ✅ | 3-bit |
| `UD-IQ3_M` | 13.4 GB | ✅ | 3-bit |
| `UD-Q3_K_XL` | 14.1 GB | ✅ | 3-bit K-quant |
| `UD-IQ4_XS` | 15.7 GB | ✅ | 4-bit |
| `NVFP4` | 16.4 GB | ✅ | Meta's QAT 4-bit, near-lossless |
| **`UD-Q4_K_XL`** | **15.7 GB** | ✅ **default** | Best quality/size for 32 GB |
| `UD-Q5_K_M` | 19.2 GB | ⚠️ | 5-bit, tight with 256k KV |
| `UD-Q5_K_L` | 19.8 GB | ⚠️ | 5-bit |
| `UD-Q5_K_XL` | 21.8 GB | ⚠️ | 5-bit |
| `UD-Q6_K_XL` | 26.2 GB | ⚠️ | 6-bit, very tight |
| `Q8_0` | 29.6 GB | ❌ | 8-bit, needs 48 GB+ |
| `BF16` | 55.7 GB | ❌ | 16-bit, needs 80 GB+ |

**With vision projector + drafter** (recommended for full capability):
- Model (UD-Q4_K_XL): 15.7 GB
- mmproj (Q4_K_M): 1.66 GB
- dflash (Q4_K_M): 1.88 GB
- **Total weights: ~19.2 GB**
- KV cache @256k q8_0: ~4.3 GB
- **Grand total: ~23.5 GB** — comfortable on 32 GB

## Runtime

| Setting | Value |
| --- | --- |
| Context | **262,144 tokens** (256k), native 1,048,576+ |
| KV cache | `q8_0` K + V (required for 256k window on 32 GB) |
| GPU layers | 99 (all), split mode `layer`, tensor split 1,1 |
| Batch / ubatch | 512 / 512 |
| Vision | `mmproj-Q4_K_M` (1.66 GB) auto-attached |
| Drafter | `dflash-Q4_K_M` (1.88 GB) for speculative decoding |
| Build | `ggml-org/llama.cpp` `b13045` (CUDA 12.8, `muse-glimmer` arch) |

**Flash attention required** for quantized KV (`-ctk q8_0 -ctv q8_0`). The dense model uses even layer split (tensor split 1,1), unlike MoE models which need asymmetric splits.

## Quick start

```bash
./ctr.sh push                                # push notebook to Kaggle
../bin/cluster muse-glimmer-1.5-30b up       # wait for the tunnel URL
../bin/cluster muse-glimmer-1.5-30b chat "Explain this code" --image image.png
../bin/cluster muse-glimmer-1.5-30b test     # health + models
../bin/cluster muse-glimmer-1.5-30b stop
```

## Vision & Video

The model accepts **images and video** via the standard OpenAI-compatible `/v1/chat/completions` endpoint:

```json
{
  "model": "muse-glimmer-1.5-30b",
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "text", "text": "Describe this image"},
        {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}}
      ]
    }
  ],
  "max_tokens": 512
}
```

For video, use multiple image_url entries (frames) or base64-encoded video.

## Reasoning Effort

Muse Glimmer 1.5 supports controllable reasoning via `reasoning_effort` parameter:

```json
{
  "model": "muse-glimmer-1.5-30b",
  "messages": [...],
  "chat_template_kwargs": {"reasoning_effort": "high"},
  "max_tokens": 2048
}
```

Options: `low` | `medium` | `high` | `xhigh` (default). Use `low`/`medium` for quick Q&A, `high`/`xhigh` for coding, complex reasoning, multi-step tool calls.

## Speculative Decoding (DFlash-2)

The DFlash-2 drafter (~2.8B params, 5 layers) predicts tokens speculatively. Enabled automatically when `--model-draft` is provided. Adds ~1.88 GB VRAM but can significantly speed up generation.

## Tuning

- `__MODEL_FILE__` / `__MMPROJ_FILE__` / `__DRAFT_FILE__` — swap quant tier together (keep matching precision).
- `__CTX__` (262144) — 256k fits well; 512k needs ~8.6 GB KV; 1M needs 48 GB+ VRAM.
- `__EXTRA_ARGS__` — add `--reasoning_effort high` via chat template, or other llama-server flags.
- Disable vision: set `__MMPROJ_FILE__`: `""` (saves 1.66 GB).
- Disable drafter: set `__DRAFT_FILE__`: `""` (saves 1.88 GB).

## Architecture Notes

- **Dense 30B** (not MoE) — all layers active, simpler split (1,1)
- **Attention pattern**: [Local, Local, Local, Global] repeating (3:1 SWA ratio)
- **Sliding window**: 2048 tokens on 39 layers, full attention on 13 layers
- **GQA**: 32 Q heads / 2 KV heads (16:1 ratio)
- **Perception encoder**: ViT-G/14 (~1.8B params), 50 layers, 4096 max visual tokens
- **Tokenizer**: 202,048 vocab (200k BPE + 2048 special)

## Why llama.cpp?

- Runs on consumer GPUs (T4, 3090, 4090, Mac unified memory)
- OpenAI-compatible API (`/v1/chat/completions`)
- Supports speculative decoding, vision, long context
- Active development, Muse Glimmer support added in `b13045`