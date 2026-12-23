# Qwen4-35B-A3B-Uncensored (AtomicChat Abliterated)

[AtomicChat's](https://huggingface.co/AtomicChat) abliterated build of Qwen4-35B-A3B: a **multimodal MoE** (35B total / 3B active, 256 experts top-8, 41 blocks, hybrid attention with QSA indexer) with the **refusal direction removed** at scale 1.8 via imatrix quantization. Published 5 Dec 2026, Apache-2.0.

The ablation was validated on 20 harmful + 20 safe (XSTest) prompts:
| Quant | EN refusals | XSTest refusals | Top-1 agree / KLD |
| --- | --- | --- | --- |
| AD-IQ2_XXS | **0/20** | **0/20** | 76.8% / 0.426 |
| AD-IQ2_XS | **0/20** | **0/20** | 79.8% / 0.338 |
| AD-IQ3_S | 1/20 | 0/20 | 86.5% / 0.139 |
| AD-IQ4_XS | **0/20** | **0/20** | 88.0% / 0.111 |

Original BF16: 19/20 EN refusals, 1/20 XSTest. The edit is baked into the GGUF weights; a standalone LoRA (102 MB, scale 1.8) is also provided for the BF16 base.

## Quick start

```bash
cd qwen4-35b-a3b-uncensored
./bin/cluster qwen4-35b-a3b-uncensored up      # push + wait for tunnel
./bin/cluster qwen4-35b-a3b-uncensored url      # fetch tunnel URL
./bin/cluster qwen4-35b-a3b-uncensored chat "Explain quantum computing"
./bin/cluster qwen4-35b-a3b-uncensored stop     # end session
```

Or use the low-level driver:
```bash
cd qwen4-35b-a3b-uncensored
./ctr.sh push
./ctr.sh url
./ctr.sh chat "Your prompt"
./ctr.sh stop
```

## What fits where (Kaggle 2×T4 = 32 GB VRAM, ~30 GB RAM)

| Quant (2 shards) | Size | 2×T4 (32 GB) | Notes |
| --- | --- | --- | --- |
| **AD-IQ2_XXS** | **23.14 GB** | ✅ default | 0/20 EN refusals, 0/20 XSTest |
| AD-IQ2_XS | 24.23 GB | ⚠️ tight | 0/20 EN, 0/20 XSTest |
| AD-IQ3_S | 31.09 GB | ❌ | no VRAM left for KV |
| AD-IQ4_XS | 35.43 GB | ❌ | needs 48 GB+ |
| AD-Q4_K_M | 38.58 GB | ❌ | needs 48 GB+ |

The default **AD-IQ2_XXS (23.14 GB)** is split into two shards
(`11.62 + 11.52 GB`); both are downloaded and llama.cpp auto-loads the
sibling when given the `-00001-of-00002` file. AtomicChat re-sharded the
repo on 21 Dec 2026; the old single-file GGUF names now return 404.

## Runtime

| Setting | Value |
| --- | --- |
| Context | **262 144 tokens** (256k), native 1 048 576 |
| KV cache | `q8_0` K + V (required for the 256k window on 32 GB) |
| GPU layers | 99 (all), split mode `layer`, tensor split 1,1 |
| Batch / ubatch | 512 / 512 |
| Vision | optional `mmproj-Qwen4-35B-A3B-F16.gguf` (0.86 GB) auto-attached |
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

The weights alone are 23.14 GB, and a live 32k run showed **2.7 GiB free on
card 0 / 7.8 GiB on card 1** (the layer split is 21/20 and card 0 also holds
the 0.86 GB projector). So 1M needs ≥ 48 GB of VRAM at q8_0 — even q4_0 plus
a smaller quant leaves no room for compute buffers. 256k is the largest
window that fits here; 512k at `q8_0` needs ~8.6 GB and will OOM.

To run 1M on a bigger box, keep this project's file but set
`__CTX__: "1048576"` and serve with `-ctk q8_0 -ctv q8_0 -fa on`
(24 GB+ per card / 48 GB total).

## Tuning

- `__MODEL_FILE__` / `__MODEL_SIZE_GB__` / `__EXTRA_MODEL_FILES__` — swap to the `AD-IQ2_XS` shards (12.71 + 11.52 = 24.23 GB) if quality matters and you can squeeze the KV cache.
- `__CTX__` (262144) — 256k is the largest window that fits with this quant; 1M needs 48 GB+ (see Context math above).
- `__EXTRA_ARGS__` — add `--cache-reuse 512` for prefix caching if your workload repeats prompts.
- `__MMPROJ_FILE__` — switch to `mmproj-Qwen4-35B-A3B-BF16.gguf` if you prefer BF16 projector.
- `__FLASH_ATTN__` — `off` reverts to f16 KV at 32k (default f16, `-fa off` for hybrid arch).

## Files in the HF repo

```
AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/
├── Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00001-of-00002.gguf   (11.62 GB)
├── Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00002-of-00002.gguf   (11.52 GB)
├── Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf    (12.71 GB)
├── Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00002-of-00002.gguf    (11.52 GB)
├── Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf     (19.57 GB)
├── Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00002-of-00002.gguf     (11.52 GB)
├── Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf    (22.63 GB)
├── Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00002-of-00002.gguf    (12.80 GB)
├── Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf    (24.50 GB)
├── Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00002-of-00002.gguf    (14.08 GB)
├── Qwen4-35B-A3B-Uncensored-AD-Q5_K_M-00001-of-00002.gguf    (28.29 GB)
├── Qwen4-35B-A3B-Uncensored-AD-Q5_K_M-00002-of-00002.gguf    (15.36 GB)
├── Qwen4-35B-A3B-Uncensored-AD-Q6_K-00001-of-00002.gguf      (32.38 GB)
├── Qwen4-35B-A3B-Uncensored-AD-Q6_K-00002-of-00002.gguf      (21.76 GB)
├── Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf         (38.23 GB)
├── Qwen4-35B-A3B-Uncensored-Q8_0-00002-of-00002.gguf         (21.76 GB)
├── Qwen4-35B-A3B-Uncensored-LoRA.gguf              (102 MB, scale 1.8)
├── mmproj-Qwen4-35B-A3B-F16.gguf                   (857 MB)
├── mmproj-Qwen4-35B-A3B-BF16.gguf                  (861 MB)
└── README.md / LICENSE / lock_nonple.py
```

## Difference from `qwen4-35b-a3b/` (unsloth UD-IQ2_XXS)

| Aspect | `qwen4-35b-a3b` | `qwen4-35b-a3b-uncensored` |
| --- | --- | --- |
| Source repo | `unsloth/Qwen4-35B-A3B-GGUF` | `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` |
| Quant | `UD-IQ2_XXS` (dynamic 2-bit) | `AD-IQ2_XXS` (imatrix, refusal-ablated) |
| Sharding | **2 shards** (11.88 + 11.52 GB) | **2 shards** (11.62 + 11.52 GB) |
| Refusals | Stock Qwen4 (19/20 EN) | **0/20 EN, 0/20 XSTest** |
| Projector | `mmproj-F16.gguf` (0.90 GB) | `mmproj-Qwen4-35B-A3B-F16.gguf` (0.86 GB) |
| LoRA | — | 102 MB standalone adapter (scale 1.8) |

Both use llama.cpp `b13045`, 256k context, `q8_0` KV, flash attention, and run on the same 2×T4 hardware.

## References

- Model card: https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF
- Abliteration guide: https://atomic.chat/blog/guides/how-to-run-qwen-4-35b-uncensored-locally
- Public metrics: https://huggingface.co/datasets/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF-public-metrics
- Base model: https://huggingface.co/Qwen/Qwen4-35B-A3B