# NVIDIA Nemotron Labs Dory2.0-4B — Looped Hybrid Reasoning on Kaggle 2×T4

Runs **`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`** (official GGUF
`NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf`, 8.24 GB) with a Dory2-enabled
`llama.cpp` build on free Kaggle 2× Tesla T4 GPUs, exposing the standard
OpenAI-compatible API + Web UI via Cloudflare tunnels and `bin/cluster`.

## Model Details

| Property | Value |
| --- | --- |
| Architecture | Looped hybrid Gated DeltaProduct (GDP) + attention (`dory2`) |
| Parameters | 4B (BF16) |
| Structure | 14 input layers → 24-layer shared recurrent block × `K` loops → 14 output layers |
| Loop count | `K = 1..4` per request; default here **2** |
| Context | Up to **262,144 tokens** |
| Source | `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF` |
| Quant | Official BF16 GGUF, 8.24 GB (`Q4_K_M` ~2.7 GB / `Q8_0` ~4.4 GB also available in `Xylolabs/...-GGUF`) |
| Engine | `llama.cpp` PR #32766 fork: `shan18/llama.cpp` branch `nemotron-academia`, pinned commit `c7a2009584dce855eb7dece379010e89f1ceb521` (built from source on Kaggle) |

**Why looping matters:** applying the shared 24-layer block twice (K=2) or four
times (K=4) raises SWE-bench Verified from 47.1 (K=1) → 61.5 (K=2) → 65.5
(K=4), AIME25 74.8 → 91.4 → 94.6, and cuts generated reasoning tokens by
34–44%. `last_loop` KV caching keeps attention KV memory at the one-loop size
regardless of K.

## Runtime

- `-ngl 99`, layer split across both T4s (`-ts 1,1`)
- `-c 262144`, `-ctk q8_0 -ctv q8_0`, `-fa on` (512K not supported: model max is 256K)
- `-b 512 -ub 512`, `-np 1`
- `dory2.num_loops=2`, `dory2.recurrent_kv_cache_mode=last_loop`
- Reasoning enabled by default (`--reasoning on`, temp 1.0, top_p 0.95)

### Changing the loop count

Edit `__EXTRA_ARGS__` in `kernel_config.py` (or override on push):

```bash
# Fastest (1 loop)
__EXTRA_ARGS__="-b 512 -ub 512 -fa on -ctk q8_0 -ctv q8_0 -ts 1,1 --reasoning on --temp 1.0 --top-p 0.95 --override-kv dory2.num_loops=int:1,dory2.recurrent_kv_cache_mode=str:last_loop" ./ctr.sh push

# Highest accuracy (4 loops)
# dory2.num_loops=int:4
```

Other quant override example:

```bash
__MODEL_REPO__="Xylolabs/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF" \
__MODEL_FILE__="NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf" \
__MODEL_SIZE_GB__="2.69" ./ctr.sh push
```

## Quick Start

```bash
../bin/cluster dory-2.0-4b up          # push + wait for tunnel URL
../bin/cluster dory-2.0-4b health
../bin/cluster dory-2.0-4b test
../bin/cluster dory-2.0-4b chat --temperature 1.0 "What is 17 * 23?"
../bin/cluster dory-2.0-4b agent       # opencode agent
../bin/cluster dory-2.0-4b stop
```

Manual interactive notebook workflow works the same as other projects: start the
notebook from Kaggle UI, keep the keep-alive cell running, then:

```bash
./bin/cluster dory-2.0-4b url https://<name>.trycloudflare.com
./bin/cluster dory-2.0-4b agent
```

## Notes

- First run builds `llama-server` from source (~5–10 min on Kaggle CPU) because
  Dory2 support is not in a released llama.cpp build yet. Once built it is
  cached for that session only.
- Tool calling: upstream recommends vLLM's `qwen3_coder` tool parser for strict
  structured tool calls; llama.cpp support may vary with the PR branch.
