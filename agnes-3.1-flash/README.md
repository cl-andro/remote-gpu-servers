# Agnes-3.1-Flash — 42B-A4.4B multimodal MoE on Kaggle 2×T4

Serves **`Agnes-AI/Agnes-3.1-Flash`** (Agnes AI / Sapiens AI, Apache 2.0) from
QMint's split GGUF tiers with **`llama.cpp` `b13879`**, exposing the standard
OpenAI-compatible API + Web UI through Cloudflare tunnels and `bin/cluster`.

Agnes 3.1 Flash is a hybrid **Gated DeltaNet + sparse-attention MoE**
vision-language model: **~42B total / ~4.4B active** text parameters, plus a
**20B per-layer n-gram embedding table** that lives in host RAM, a 0.9B MTP
module, a 0.45B ViT vision encoder and a **1,048,576-token** context.

## Model Details

| Property | Value |
| --- | --- |
| Publisher | Agnes AI |
| Architecture | Hybrid `agnes_moe`: per 4 layers, 3 × (Gated DeltaNet → MoE) + 1 × (Sparse Attention → MoE) |
| MoE | 256 routed experts, top-8 routing + 1 shared expert per layer |
| Parameters | ~42B total / ~4.4B active text; + 20B n-gram PLE (host RAM); + 0.9B MTP; + 0.45B vision |
| Layers | 48 (12 full/sparse-attention + 36 linear-attention); layers 16–27 are weight-shared ×3 |
| Context | 1,048,576 native; **32,768 default here** |
| Modalities | Text + images (mmproj); video processors exist upstream, not wired in this llama.cpp path |
| Thinking | On by default (`reasoning_effort=xhigh`; `low` / `medium` / `xhigh`), native tool calls |
| Upstream source | `Agnes-AI/Agnes-3.1-Flash` (BF16, 37 shards, 127.2 GB) |
| GGUF source | `qmint-ai/Agnes-3.1-Flash-GGUF` (`QM-IQ4_XS-2bitPLE`, 2 shards) |
| Vision projector | `Preyazz/Agnes-3.1-Flash-GGUF` → `mmproj-Agnes-3.1-Flash-F16.gguf` (0.90 GB) |
| Engine | `llama.cpp` release **`b13879`** (includes PR #34916 PLE fixes; qmint verified `1d113fe`) |
| License | Apache 2.0 |

Upstream evaluation snapshot (vendor-run, not independently reproduced here):
DeepSWE 1.1 **73.45**, GPQA-Diamond **85.86**, HLE-Diamond **23.80**,
OfficeQA Pro v2 **34.40**, MMMU-Pro **74.05**, Terminal-Bench 4.1 **27.87**,
Terminal-Bench-Science **14.90**.

## Why not the original BF16 weights?

The BF16 checkpoint is **127.2 GB on disk**, needs **~84 GB GPU memory** before
KV cache, and its 20B n-gram table needs **~41 GB host RAM**. Kaggle gives
2 × 15 GiB usable VRAM (~30 GiB total), ~29 GB RAM and ~73 GB disk, so the
original is not runnable. The GGUF tiers split the model so the 42B-A4.4B trunk
fits across both T4s while the n-gram table stays in host memory.

## What fits where (2×T4 = 32 GB VRAM, ~29 GB RAM)

`qmint-ai/Agnes-3.1-Flash-GGUF` tiers (trunk shard 00001 → GPU; PLE shard
00002 → host RAM via `-ot per_layer_token_embd=CPU`):

| Tier | Trunk (GPU) | PLE shard (host) | Total | Fit on Kaggle 2×T4 |
| --- | ---: | ---: | ---: | --- |
| `QM-IQ4_XS-4bitPLE` | 23.69 GB | 11.52 GB | 35.2 GB | ⚠️ Best fidelity; ~10.7 GiB PLE in 29 GB host RAM is tight |
| **`QM-IQ4_XS-2bitPLE`** | **23.69 GB** | **5.76 GB** | **29.4 GB** | ✅ **Default** — near-lossless, ~5.4 GiB PLE in host RAM |
| `QM-IQ4_XS-1bitPLE` | 23.69 GB | 2.88 GB | 26.6 GB | ⚠️ Fast all-GPU option, but leaves only ~4 GiB total VRAM headroom |
| `QM-IQ3_S-1bitPLE` | 18.64 GB | 2.88 GB | 21.5 GB | ✅ Most VRAM headroom — best for 131k/262k context |
| `QM-IQ2_M-1bitPLE` | 16.13 GB | 2.88 GB | 19.0 GB | ✅ Fits, but measurable quality drops |

qmint's measured quality/speed on RTX 5090 (upstream `llama.cpp` `1d113fe`):

| Tier | Wiki KLD | MMLU-Pro-500 | HumanEval+ | MATH-500 | ToolCall-100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `QM-IQ4_XS-4bitPLE` | 0.0367 | 56.8% | 89.6% | 94.4% | 100% |
| **`QM-IQ4_XS-2bitPLE`** | **0.0548** | **55.6%** | **87.8%** | **93.8%** | **99%** |
| `QM-IQ4_XS-1bitPLE` | 0.0949 | 56.0% | 86.6% | 93.4% | 100% |
| `QM-IQ3_S-1bitPLE` | 0.1463 | 53.6% | 86.0% | 91.6% | 100% |
| `QM-IQ2_M-1bitPLE` | 0.2219 | 51.2% | 82.3% | 90.4% | 99% |

The three `QM-IQ4_XS-*` tiers show no statistically significant drops vs the
Q8_0 reference across qmint's evaluated suites; the 2-bit PLE tier is the best
quality/host-RAM compromise on Kaggle.

## Runtime

| Setting | Value |
| --- | --- |
| Context | **32,768 tokens** (1M native) |
| KV cache | `q8_0` K + V, `-fa on` (required for quantized KV) |
| GPU layers | 99 (all trunk layers), split mode `layer`, `-ts 0.95,1.05` |
| PLE offload | `-ot per_layer_token_embd=CPU` → 20B n-gram table stays in host RAM |
| Batch / ubatch | 512 / 512 |
| Sampler defaults | `--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0` |
| Thinking | On by default (`xhigh`), disable per request with `--no-think` |
| Build | `ggml-org/llama.cpp` `b13879` (prebuilt CUDA 12.8; source-build fallback) |

### Memory math

- Trunk shard: 23.69 GB = **22.07 GiB**, split ~10.5 GiB on GPU0 / ~11.5 GiB on
  GPU1 with `-ts 0.95,1.05` (GPU0 also carries the 0.84 GiB F16 mmproj).
- PLE shard: 5.76 GB = **5.36 GiB** in host RAM (not VRAM).
- 32k `q8_0` KV is small because only **12 of 48 layers** are global attention
  (2 KV heads, head_dim 256); the other 36 are constant-state linear-attention.
  Total VRAM headroom is ~6 GiB across both cards before compute buffers.
- The GGUF preserves the MTP layer (`blk.48`); llama.cpp logs `unused tensor
  blk.48.*` warnings at load — benign.

Raising context beyond 32k uses VRAM headroom; 131k or 262k is safer on
`QM-IQ3_S-1bitPLE` (18.64 GB trunk) than on the 4-bit trunk. Full 1M needs
far more memory than 2×T4.

## Quick Start

```bash
./bin/cluster agnes-3.1-flash up          # push + wait for the tunnel URL
./bin/cluster agnes-3.1-flash health
./bin/cluster agnes-3.1-flash test
./bin/cluster agnes-3.1-flash chat --temperature 1.0 --max-tokens 4096 "Explain the difference between Gated DeltaNet and full attention in two paragraphs."
./bin/cluster agnes-3.1-flash agent       # opencode agent (tool calling)
./bin/cluster agnes-3.1-flash stop
```

Manual interactive notebook workflow works the same as other projects: start the
notebook from Kaggle UI, keep the keep-alive cell running, then:

```bash
./bin/cluster agnes-3.1-flash url https://<name>.trycloudflare.com
./bin/cluster agnes-3.1-flash agent
```

## Thinking, tools and sampling

- **Recommended sampling (thinking mode):** `temperature=1.0`, `top_p=0.95`,
  `top_k=20`, `min_p=0`. Server defaults are set accordingly, but
  `bin/cluster chat` defaults to `--temperature 0.6`, so pass
  `--temperature 1.0` for the model card settings.
- **Thinking on by default** (`reasoning_effort=xhigh`). `bin/cluster`'s
  `--no-think` sends `chat_template_kwargs: {"enable_thinking": false}`.
  For raw clients, disable thinking with both
  `{"reasoning_effort": "off", "enable_thinking": false}`; for reasoning
  levels use `{"reasoning_effort": "low"|"medium"|"high"|"xhigh", "enable_thinking": true}`.
- Give thinking runs room: `--max-tokens 8192` (or higher), otherwise replies
  can truncate inside `<think>`.
- **Tools:** native tool calling works through `--jinja`; qmint measures 99–100%
  on ToolCall-100. Use `./bin/cluster agnes-3.1-flash agent` or
  `./bin/cluster agnes-3.1-flash tools`.
- **Vision:** the F16 mmproj is attached automatically; send images with the
  usual OpenAI `image_url` content parts (data URL or HTTP URL).

## Swapping quant / context

Any `kernel_config.py` key can be overridden on push via environment variables
(see the root README's `cluster` section). Example — 3-bit trunk + 131k context:

```bash
__MODEL_FILE__="QM-IQ3_S-1bitPLE/Agnes-3.1-Flash-QM-IQ3_S-1bitPLE-00001-of-00002.gguf" \
__MODEL_SIZE_GB__="18.64" \
__EXTRA_MODEL_FILES__="QM-IQ3_S-1bitPLE/Agnes-3.1-Flash-QM-IQ3_S-1bitPLE-00002-of-00002.gguf" \
__CTX__="131072" ./ctr.sh push
```

Example — 4-bit PLE for maximum fidelity (verify host RAM first):

```bash
__MODEL_FILE__="QM-IQ4_XS-4bitPLE/Agnes-3.1-Flash-QM-IQ4_XS-4bitPLE-00001-of-00002.gguf" \
__MODEL_SIZE_GB__="23.69" \
__EXTRA_MODEL_FILES__="QM-IQ4_XS-4bitPLE/Agnes-3.1-Flash-QM-IQ4_XS-4bitPLE-00002-of-00002.gguf" \
./ctr.sh push
```

To try the all-GPU `QM-IQ4_XS-1bitPLE` tier, also remove
`-ot per_layer_token_embd=CPU` from `__EXTRA_ARGS__` so the 2.88 GB PLE shard
loads into VRAM (both shards plus mmproj are ~25.6 GiB of the ~30 GiB usable).

## MTP (optional)

The GGUFs preserve the MTP layer (`blk.48`). MTP is off by default; to try
speculative decoding add `--spec-type draft-mtp --spec-draft-n-max 2` to
`__EXTRA_ARGS__`. This is not validated on T4 yet (qmint warns that upstream
logs unused `blk.48.*` tensors at load; Numaro reports MTP works on upstream
llama.cpp).
