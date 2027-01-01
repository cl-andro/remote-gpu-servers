# Qwen4-35B-A3B UD-Q2_K_XL — Unsloth Dynamic v3.5 MoE server on Kaggle 2×T4

© 2026 CL-Andro / Mohammad Zaid — All Rights Reserved.

[← back to Remote GPU Servers](../README.md)

Serves **`Qwen/Qwen4-35B-A3B`** with Unsloth's **Dynamic v3.5 `UD-Q2_K_XL`**
quant from **`unsloth/Qwen4-35B-A3B-GGUF`** on Kaggle 2× Tesla T4 GPUs using
**llama.cpp `b13879`**. It exposes the standard OpenAI-compatible API + Web UI
through Cloudflare tunnels and `bin/cluster`.

This is a separate project from [`qwen4-35b-a3b/`](../qwen4-35b-a3b/) so the
existing `UD-IQ2_XXS` default stays untouched while you can run the larger,
higher-fidelity Dynamic v3.5 quant.

## What changed in this quant

Unsloth's Dec 28 update rebuilt the Qwen4 quants as **Dynamic v3.5**: higher
accuracy with 10–20% fewer reasoning tokens than the earlier dynamic quants.
`UD-Q2_K_XL` is **27.68 GB total** (two shards), but only the first shard holds
the heavy trunk:

| Piece | Size | Where |
| --- | ---: | --- |
| Trunk blocks (`blk.0`–`blk.39`) | ~14.90 GB | GPU VRAM |
| Output head (`output.weight`) | ~0.11 GB | GPU VRAM |
| `token_embd.weight` | ~0.29 GB | Host RAM (`dev_input=CPU` for `qwen4exp`) |
| `per_layer_token_embd.weight` (PLE n-gram table) | 11.52 GB | Host RAM automatically |
| MTP block (`blk.40`) | ~0.48 GB | Preserved; not loaded unless MTP drafting is enabled |
| Vision projector `mmproj-F16.gguf` | 0.90 GB | GPU VRAM |

The two files are downloaded explicitly
(`UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf` = 16.16 GB and
`...-00002-of-00002.gguf` = 11.52 GB). llama.cpp is pointed at shard 1 and
auto-loads the sibling PLE shard; the 11.52 GB table stays in host RAM.

## What fits where (2×T4 = ~30 GiB usable VRAM, ~29 GB RAM)

`unsloth/Qwen4-35B-A3B-GGUF` quant ladder (all two shards, shard 2 is the
same 11.52 GB host-side PLE table):

| Quant | Shards total | GPU trunk | 2×T4 fit |
| --- | ---: | ---: | --- |
| `UD-IQ1_S` | 21.89 GB | ~9.3 GB | ✅ plenty of room, visibly lossier |
| `UD-IQ2_XXS` | 23.92 GB | ~10.9 GB | ✅ [`qwen4-35b-a3b/`](../qwen4-35b-a3b/) default |
| `UD-IQ2_XS` | 24.52 GB | ~11.5 GB | ✅ |
| `UD-IQ2_M` | 26.61 GB | ~13.6 GB | ✅ |
| **`UD-Q2_K_XL`** | **27.68 GB** | **~15.0 GB** | ✅ **default here** (Dynamic v3.5) |
| `UD-IQ3_XXS` | 28.82 GB | ~16.1 GB | ⚠️ tight with long context |
| `UD-IQ3_S` | 29.89 GB | ~17.2 GB | ⚠️ short context only |
| `UD-Q3_K_XL` | 30.88 GB | ~18.2 GB | ❌ / very tight on 32 GB with KV + buffers |
| `UD-Q4_K_XL` | 36.62 GB | ~24.0 GB | ❌ needs 48 GB+ |

## Runtime

| Setting | Value |
| --- | --- |
| Context | **262,144 tokens** (256k), native 1,048,576 |
| KV cache | `q8_0` K + V, `-fa on` (required for quantized KV) |
| GPU layers | 99 (all), split mode `layer`, tensor split `-ts 1.05,1.0` |
| Batch / ubatch | 512 / 512 |
| Vision | `mmproj-F16.gguf` (0.90 GB), auto-attached |
| Engine | `ggml-org/llama.cpp` **`b13879`** (prebuilt CUDA 12.8, source fallback) |
| Sampling | llama-server defaults; override per request from the client |
| Serve window | 360 minutes |

### Context math

Qwen4 uses `qwen4exp`: only **10 of 41 blocks** are full attention
(`full_attention_interval = 4`); the other 31 are recurrent with a constant
state. Per full-attention block/token the cache holds
`2 KV heads × (256 K + 256 V) = 1024` elements plus the QSA indexer key
(`4 × 128`, mirrored) — about **1536 elements/token across all 10 layers**.

| KV dtype | @256k total | @512k total | @1M total |
| --- | ---: | ---: | ---: |
| f16 | ~7.7 GB | ~15.4 GB | ~30.7 GB |
| **q8_0** | **~4.3 GB** | **~8.6 GB** | **~16.3 GB** |
| q4_0 | ~2.2 GB | ~4.4 GB | ~8.7 GB |

With `UD-Q2_K_XL` the GPU carries ~15.0 GB of trunk + output, 0.9 GB vision
projector and ~4.3 GB of `q8_0` KV at 256k (~20.2 GB total), leaving roughly
10 GB across both cards for compute buffers and CUDA overhead. That is tighter
than the `UD-IQ2_XXS` project (~4 GB less trunk), so 256k is the safe default.
If 256k OOMs, drop to `131072` or switch KV to `q4_0`; 512k at `q8_0` is not
recommended with this quant.

## Quick start

```bash
./ctr.sh push                                   # regenerate + push notebook
../bin/cluster qwen4-35b-a3b-ud-q2-k-xl up      # push + wait for tunnel URL
../bin/cluster qwen4-35b-a3b-ud-q2-k-xl test
../bin/cluster qwen4-35b-a3b-ud-q2-k-xl chat "Explain MoE routing in one paragraph."
../bin/cluster qwen4-35b-a3b-ud-q2-k-xl agent   # opencode agent
../bin/cluster qwen4-35b-a3b-ud-q2-k-xl stop
```

Manual interactive notebook workflow: start the notebook from the Kaggle UI,
keep the keep-alive cell running, then register the printed tunnel URL and
launch the agent:

```bash
./bin/cluster qwen4-35b-a3b-ud-q2-k-xl url https://<name>.trycloudflare.com
./bin/cluster qwen4-35b-a3b-ud-q2-k-xl agent
```

## Thinking, vision and tuning

- Qwen4 defaults to thinking mode (`reasoning_effort=high`); the model card
  recommends `temperature=1.0, top_p=0.95, top_k=20, min_p=0.0` for thinking
  and `temperature=0.7, top_p=0.80, top_k=20, min_p=0.0` for non-thinking.
  `bin/cluster --no-think` sends `enable_thinking: false`; raw clients can
  pass `chat_template_kwargs: {"reasoning_effort": "low"|"high"|"xhigh"|"off"}`.
- Vision works through the attached `mmproj-F16.gguf`.
- Swap quant on push via environment variables; for example the existing
  smaller default:

  ```bash
  __MODEL_FILE__="UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf" \
  __MODEL_SIZE_GB__="12.40" \
  __EXTRA_MODEL_FILES__="UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf" \
  ./ctr.sh push
  ```

- Lower context with `__CTX__="131072"` if startup OOMs with a larger quant.
- **MTP:** the GGUF preserves `blk.40` (`qwen4exp.nextn_predict_layers=1`).
  It is off by default; add `--spec-type draft-mtp` to `__EXTRA_ARGS__` to try
  speculative decoding (may need extra VRAM; not validated on T4 here).

## Difference from `qwen4-35b-a3b/`

| Aspect | `qwen4-35b-a3b` | `qwen4-35b-a3b-ud-q2-k-xl` |
| --- | --- | --- |
| Quant | `UD-IQ2_XXS` (dynamic 2-bit) | **`UD-Q2_K_XL`** (Dynamic v3.5) |
| Shards total | 23.92 GB | **27.68 GB** |
| GPU trunk | ~10.9 GB | **~15.0 GB** |
| Host PLE table | 11.52 GB | 11.52 GB |
| Context default | 262,144 (256k) | 262,144 (256k) |
| Engine | `llama.cpp` `b13045` | **`b13879`** |
| Quality | smaller/faster | higher-fidelity v3.5 quant, tighter VRAM |
