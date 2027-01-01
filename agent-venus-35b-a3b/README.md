# Agent-Venus-35BA3B — Agentic Multimodal MoE on Kaggle 2×T4

Serves **`inclusionAI/Agent-Venus-35BA3B`** (Venus Team, Ant Group; Apache 2.0)
from Xylolabs' single-file **`IQ4_XS`** GGUF on Kaggle 2× Tesla T4 GPUs with
**llama.cpp `b13879`**, exposing the standard OpenAI-compatible API + Web UI
through Cloudflare tunnels and `bin/cluster`.

Agent-Venus-35BA3B is an agentic fine-tune of `Qwen/Qwen4-35B-A3B` for working
with **tools, files, browsers, desktop apps and pictures**. It is a 35B-total /
~3B-active sparse MoE with 41 blocks (10 full attention + 31 recurrent/linear),
256 routed experts (top-8), a 1M-token native context and a vision encoder.

## Model Details

| Property | Value |
| --- | --- |
| Publisher | Venus Team, Ant Group (inclusionAI) |
| Base model | `Qwen/Qwen4-35B-A3B` (`Qwen4MoeForConditionalGeneration`) |
| Architecture | `qwen4exp` — hybrid sparse full attention + linear attention MoE |
| Parameters | 35B total / ~3B active per token; 256 experts top-8 |
| Layers | 41 blocks (10 full attention at `full_attention_interval=4`, 31 recurrent) |
| Context | 1,048,576 native; **131,072 (128k) default here** |
| Modalities | Text + images (Q8_0 mmproj); tool / file / browser / computer use |
| Thinking | On by default (`reasoning_effort=xhigh`; `low` / `medium` / `high` / `off`) |
| Sampling | `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0` |
| Upstream source | `inclusionAI/Agent-Venus-35BA3B` (BF16, ~112.8 GB) |
| GGUF source | `Xylolabs/Agent-Venus-35BA3B-GGUF` (`IQ4_XS`, 31.58 GB single file) |
| Vision projector | `Xylolabs/Agent-Venus-35BA3B-GGUF` → `mmproj-Agent-Venus-35BA3B-Q8_0.gguf` (0.61 GB) |
| Engine | `llama.cpp` **`b13879`** (prebuilt CUDA 12.8; model card requires `b13681+`) |
| License | Apache 2.0 |

Upstream vendor-run evaluation snapshot (not independently reproduced here):
capability mean **64.3** vs **57.3** for stock Qwen4-35B-A3B (outperforms on 19
of 20 benchmarks, ties on WebArena-Verified). Highlights: MCP-Atlas **85.7**,
Toolathlon-Verified **75.3**, AutomationBench **59.8**, SkillsBench **69.9**,
Skill-Use **76.3**, Terminal-Bench 2.1 **86.7**, OSWorld-Verified **83.1**,
SaaS-Bench **76.9**, VisBrowse **72.8**. Behavioral safety mean **81.6**.
See the [upstream model card](https://huggingface.co/inclusionAI/Agent-Venus-35BA3B)
for the full tables.

## Why not the original BF16 / vLLM?

The BF16 checkpoint is **~112.8 GB** on disk and needs far more than Kaggle's
2 × 16 GB T4s; the model card's vLLM quickstart targets a large GPU with BF16
weights. Kaggle gives 2 × 15 GiB usable VRAM (~30 GiB total), ~29 GB host RAM
and ~73 GB disk. Xylolabs' GGUF keeps the 35B trunk on the GPUs while the
11.52 GB per-layer n-gram embedding table (`per_layer_token_embd`) and 0.54 GB
`token_embd` stay in host RAM automatically for `qwen4exp` — no sibling PLE
shard is needed.

## What fits where (2×T4 = ~30 GiB usable VRAM, ~29 GB RAM)

`Xylolabs/Agent-Venus-35BA3B-GGUF` tiers (all single-file; quality from
Xylolabs' `accuracy-by-size.csv`, mean KL ↓ / top-1 ↑):

| Quant | File size | On-card GPU | Host side (PLE + emb + MTP) | Mean KL | Top-1 | 2×T4 fit |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `Q6_K` | 53.00 GB | 29.76 GB | ~23.2 GB | 0.0649 | 93.26% | ❌ needs 48 GB+ |
| `Q5_K_M` | 41.85 GB | 25.35 GB | ~16.5 GB | 0.0785 | 92.48% | ⚠️ per-card VRAM tight |
| `Q4_K_M` | 35.95 GB | 23.29 GB | ~12.7 GB | 0.0976 | 91.40% | ⚠️ tight on 32 GB |
| **`IQ4_XS`** | **31.58 GB** | **18.92 GB** | **~12.7 GB** | **0.1188** | **89.56%** | ✅ **default here** |
| `IQ3_M` | 29.91 GB | 17.25 GB | ~12.7 GB | 0.1343 | 88.66% | ✅ more VRAM headroom |
| `IQ3_S` | 28.35 GB | 15.69 GB | ~12.7 GB | 0.1606 | 87.62% | ✅ |
| `IQ3_XXS` | 27.28 GB | 14.62 GB | ~12.7 GB | 0.1766 | 86.82% | ✅ |
| `Q2_K_XL` | 26.21 GB | 13.55 GB | ~12.7 GB | 0.2049 | 85.82% | ✅ best for 256k–512k context |

All tiers from `Q4_K_M` down keep the same ~12.7 GB host-side footprint
(11.52 GB IQ4_NL n-gram table + token embedding + MTP block); `Q5_K_M` and
`Q6_K` enlarge the PLE table as well.

`IQ4_XS` (89.56% top-1) is the best quality/headroom compromise on 2×T4: the
on-card weights leave enough room for a **128k** KV cache and compute buffers.
`Q2_K_XL` trades ~4 points of top-1 for ~5.4 GB more VRAM headroom if you want
long context. Xylolabs' own hardware table is conservative (24 GB single card →
`IQ4_XS` at 32k); Kaggle's ~30 GiB split across two cards allows the 128k
default here.

## Runtime

| Setting | Value |
| --- | --- |
| Context | **131,072 tokens** (128k), native 1,048,576 |
| KV cache | `q8_0` K + V, `-fa on` (required for quantized KV) |
| GPU layers | 99 (all trunk layers), split mode `layer`, `-ts 0.95,1.05` |
| PLE placement | `token_embd` + `per_layer_token_embd` stay in host RAM (qwen4exp `dev_input=CPU`) |
| Batch / ubatch | 512 / 512 |
| Sampler defaults | `--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0` |
| Thinking | On by default (`xhigh`); disable with `--no-think` / `enable_thinking: false` |
| Tool calling | Native via `--jinja` (always passed) |
| Vision | `mmproj-Agent-Venus-35BA3B-Q8_0.gguf` (0.61 GB) auto-attached |
| Build | `ggml-org/llama.cpp` `b13879` (prebuilt CUDA 12.8, source fallback) |
| Serve window | 660 minutes |

### Memory math

- **GPU weights:** 18.92 GB (17.62 GiB) total: ~18.53 GB trunk + 0.35 GB output
  head, split ~8.8 GiB per T4 with `-ts 0.95,1.05` (GPU0 also carries the
  0.61 GB / 0.57 GiB Q8_0 mmproj).
- **Host RAM:** ~11.52 GB PLE n-gram table + ~0.54 GB `token_embd` ≈ 12.06 GB
  (11.2 GiB), well within ~29 GB host RAM.
- **KV at 128k:** only 10 of 41 blocks are full attention
  (`full_attention_interval=4`), so `q8_0` KV is ~2.04 GB total (~0.95 GiB per
  card) including the QSA indexer. Total on-card ≈ 21.6 GB, leaving ~8–9 GiB
  across both cards for compute buffers and CUDA overhead.
- **MTP:** the GGUF preserves `blk.40` (~0.52 GB), off by default; add
  `--spec-type draft-mtp` to `__EXTRA_ARGS__` to experiment (extra VRAM).
- The Q8_0 vision projector is used because T4 (sm_75) has no native BF16;
  Xylolabs also ships a 0.90 GB BF16 projector.

## Quick start

```bash
./ctr.sh push                                   # regenerate + push notebook
../bin/cluster agent-venus-35b-a3b up           # push + wait for tunnel URL
../bin/cluster agent-venus-35b-a3b health
../bin/cluster agent-venus-35b-a3b test
../bin/cluster agent-venus-35b-a3b chat --temperature 1.0 --max-tokens 4096 "How would you check a spreadsheet for duplicate invoices?"
../bin/cluster agent-venus-35b-a3b tools        # tool-calling smoke test
../bin/cluster agent-venus-35b-a3b agent        # opencode agent (tool calling)
../bin/cluster agent-venus-35b-a3b stop
```

Manual interactive notebook workflow: start the notebook from the Kaggle UI,
keep the keep-alive cell running, then register the printed URL:

```bash
./bin/cluster agent-venus-35b-a3b url https://<name>.trycloudflare.com
./bin/cluster agent-venus-35b-a3b agent
```

## Thinking, tools and sampling

- **Sampling defaults:** server flags match both cards (`temp 1.0`, `top_p 0.95`,
  `top_k 20`, `min_p 0.0`). `bin/cluster chat` defaults to a lower temperature,
  so pass `--temperature 1.0` for model-card sampling.
- **Thinking on by default** with `reasoning_effort=xhigh`. Give runs enough
  output room (`--max-tokens 4096` or more), because requests can otherwise
  truncate inside the thinking block. Disable per request with
  `chat_template_kwargs: {"enable_thinking": false}` (what `--no-think` sends),
  or lower effort with `{"reasoning_effort": "low"}`.
- **Tools:** native tool calling goes through `--jinja`; use
  `./bin/cluster agent-venus-35b-a3b agent` or `tools`. For computer-use
  tasks, upstream ships 19 native desktop tools in its CUA skill.
- **Vision:** send images with standard OpenAI `image_url` content parts (data
  URL or HTTP URL); the Q8_0 projector is attached automatically.

## Swapping quant / context

Any `kernel_config.py` key can be overridden on push via environment variables.
Example — `Q2_K_XL` for a much longer context window:

```bash
__MODEL_FILE__="Agent-Venus-35BA3B-Q2_K_XL.gguf" \
__MODEL_SIZE_GB__="26.21" \
__CTX__="262144" ./ctr.sh push
```

Example — `IQ3_M` for extra VRAM headroom (top-1 88.66%):

```bash
__MODEL_FILE__="Agent-Venus-35BA3B-IQ3_M.gguf" \
__MODEL_SIZE_GB__="29.91" ./ctr.sh push
```

To try 256k with `IQ4_XS`, push with `__CTX__="262144"` and check the startup
log / `nvidia-smi` for OOM; drop back to 128k or switch to `Q2_K_XL` if tight.

## References

- Upstream model: https://huggingface.co/inclusionAI/Agent-Venus-35BA3B
- GGUF quants: https://huggingface.co/Xylolabs/Agent-Venus-35BA3B-GGUF
- Model Zoo guide: https://modelzoo.xylolabs.com/m/agent-venus-35ba3b-gguf/
- Project page / CUA skill: https://github.com/inclusionAI/Agent-Venus/
- Qwen4-35B-A3B base: https://huggingface.co/Qwen/Qwen4-35B-A3B
