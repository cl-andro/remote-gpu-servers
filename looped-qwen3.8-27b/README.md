# Looped-Qwen3.8-27B — vLLM plugin recipe (⚠️ not runnable on Kaggle T4)

© 2026 CL-Andro / Mohammad Zaid — All Rights Reserved.

[← back to Remote GPU Servers](../README.md)

Runs **`sliderforthewin/Looped-Qwen3.8-27B`** — Inkling-style looping applied to
the frozen `Qwen/Qwen3.8-27B` base via a **240 MB gated-workspace adapter** + a
calibrated **BF16 MTP drafter**. It served through **vLLM** (CUDA) with the
`vllm_looped_qwen38` plugin; there is **no GGUF** and it does **not** run on
llama.cpp or the Scream-P100 `ink2` engine.

## ⚠️ Documented limitation — needs 48 GB+ VRAM

| Hardware | dtype | Status |
| --- | --- | --- |
| 80 GB+ single GPU (H100/A100/5090/Mac Mix) | BF16 | ✅ works (upstream validated) |
| 2 × 24 GB (e.g. dual 4090/5090/A10G) | FP8 | ✅ works |
| **Kaggle 2 × T4 (16 GB each = 32 GB)** | — | ❌ **base 27B cannot fit** |

The notebook **fails fast with a clear message** when it detects insufficient
VRAM (default `__MIN_VRAM_GB__=48`) instead of silently OOM-ing. Run this
project only on hardware that meets the requirement.

## What the notebook does (on capable hardware)

1. `pip install vllm` + the `vllm_looped_qwen38` plugin
   (`git+https://github.com/jasontitus/loopedqwen.git#subdirectory=vllm_looped_qwen38`).
2. Serves `Qwen/Qwen3.8-27B` with
   `--hf-overrides {"architectures": ["LoopedQwen3_5ForCausalLM"]}`.
3. The plugin auto-downloads `v3.1/ckpt_200.safetensors` from Hugging Face at
   first start.
4. Publishes the standard two Cloudflare tunnels so `bin/cluster` works.

If `Qwen/Qwen3.8-27B` is gated for your account, set `__HF_TOKEN__` in
`kernel_config.py` (or `HF_TOKEN` in the env).

## Quick start

```bash
./ctr.sh push                                  # push the notebook to Kaggle
../bin/cluster looped-qwen3.8-27b up           # wait for the tunnel URL
../bin/cluster looped-qwen3.8-27b chat "Solve AIME 2025 Q17 step by step."
../bin/cluster looped-qwen3.8-27b agent
../bin/cluster looped-qwen3.8-27b stop
```

## Tuning

- `__MAX_MODEL_LEN__` (81920) — context window for vLLM.
- `__MIN_VRAM_GB__` (48) — preflight gate.
- `__HF_TOKEN__` — required for gated base repos.
- `__VLLM_EXTRA_ARGS__` — extra `vllm serve` flags (e.g. `--quantization`).

## Stopping

```bash
./ctr.sh stop
```
