# Inkling-2-Mini-Free‑thinker — uncensored Inkling 2 via the Scream-P100 `ink2` engine

© 2026 CL-Andro / Mohammad Zaid — All Rights Reserved.

[← back to Remote GPU Servers](../README.md)

Serves **Inkling-2-Mini** through the **Scream-P100 `ink2` engine** — a bespoke
CUDA engine (not llama.cpp, not Strata) written from scratch for Inkling 2's
looped MoE. On two Tesla-class 16 GB cards it keeps the **whole model in VRAM**
and writes at **~90–100 tok/s with DSpark drafts** (upstream llama.cpp: ~13 tok/s
on the same cards).

> **Which weights this runs:** the engine's GGUF reader only understands the
> **NVFP4 + Q8_0** tensor layout (F32/F16/Q8_0/IQ4_NL/IQ3_XXS/NVFP4). The
> linked fine-tune (`Abiray/Inkling-2-Mini-Uncensored-GGUF`) ships K‑quants
> (Q4_K_M etc.) that this engine hard-rejects (`ffn…exps` must be NVFP4 or
> Q8_0). So this project serves the **engine-native recipe** — the
> Xylolabs NVFP4 + Q8_0 GGUF plus the DSpark drafter — and links the uncensored
> repo as the fine-tune you can re-export into that layout if you want those
> exact weights through `ink2`.

## Why the Scream-P100 `ink2` engine

| | llama.cpp (same cards) | **ink2** |
| --- | --- | --- |
| Fresh writing, DSpark drafts | ~13 tok/s | **~91–97 tok/s** |
| Reading a 4k prompt | ~143 tok/s | **~1,031 tok/s** |
| Context | 32k measured | **256k / 512k** |
| Whole model in VRAM | no | **yes (8.9 GB/card)** |

## What makes this run on Kaggle (T4, sm_75)

The engine ships prebuilt for **P100 (sm_60)**. The notebook:

1. clones Scream-P100 (pinned to `b9e9c66`),
2. **recompiles `ink2_v1` for T4 (`sm_75`)** with the notebook's own `nvcc`,
3. builds the CPU llama.cpp pieces the server needs (`llama-tokenize` +
   `gguf-py`),
4. downloads the engine-native model + DSpark drafter (+ mmproj for vision),
5. runs `ink2_server.py` (OpenAI-compatible, `/v1/chat/completions`,
   `reasoning_content`, tools, pictures) and publishes the standard two
   Cloudflare tunnels.

## Quick start

```bash
./ctr.sh push                  # push the notebook to Kaggle and start the build
../bin/cluster inkling-2-mini-uncensored up    # wait for the tunnel URL
../bin/cluster inkling-2-mini-uncensored chat "Explain gated delta networks."
../bin/cluster inkling-2-mini-uncensored agent # use it as an opencode agent
../bin/cluster inkling-2-mini-uncensored stop  # release the GPU
```

Build is the long pole (~10–25 min on Kaggle's 4 vCPU): `ink2_v1` for sm_75 +
a CPU llama.cpp for the tokenizer. Model download is another ~18 GB. The GPU
becomes reachable through the tunnel only after both finish.

## Tuning

- `__CTX__` (65536) — the KV window; 131072/262144 are fine on 16 GB/card with the drafter.
- `__INK2_DRAFTER__` (`dspark`) — DSpark is the validated drafter. `dflash2` is
  an upstream extension; this notebook keeps DSpark for reliability.
- `__INK2_PICTURES__` (`1`) — set `0` to skip the vision projector (~0.64 GB).
- `__INK2_ARCH__` (`75`) — leave it (Kaggle T4 = sm_75).

## Fine-tune mapping (your weights through `ink2`)

`Abiray/Inkling-2-Mini-Uncensored-GGUF` is the **abliterated (uncensored)
Inkling-2-Mini** — same architecture, and the abliteration only touched 20 BF16
attention projections (`attn.wo_ud`, layers 4–23); every MoE expert is
byte-identical to base. To run those exact weights through `ink2`:

- Use the **Q8_0** GGUF (26.4 GB) or a Q4_0/IQ4_NL build — `ink2`'s GGUF reader
  accepts Q8_0/Q4_0/IQ4_NL. K-quants (Q4_K_M/Q5_K_M/Q6_K) are rejected.
- Or re-quantize the uncensored checkpoint to the NVFP4 layout and point
  `__MODEL_FILE__` at it.

## Stopping

```bash
./ctr.sh stop
```

The control tunnel ends the session so the GPU quota is released.
