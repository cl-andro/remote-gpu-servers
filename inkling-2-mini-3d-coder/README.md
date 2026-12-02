# Inkling-2-Mini-3D-Coder — via the Scream-P100 `ink2` engine

© 2026 CL-Andro / Mohammad Zaid — All Rights Reserved.

[← back to Remote GPU Servers](../README.md)

Serves **Inkling-2-Mini** through the **Scream-P100 `ink2` engine** — the
bespoke CUDA engine (not llama.cpp) built for Inkling 2's looped MoE that holds
the **whole model in VRAM** and writes at **~90–100 tok/s with DSpark drafts**.

Links **`ccore/Inkling-2-Mini-3D-Coder`** — an Inkling-2-Mini LoRA fine-tune that
generates interactive **Three.js scenes** from text prompts (~35% fewer tokens).
CCORE's GGUFs (Q4_K_M / Q8_0 / F16) are described in the engine caveat below.

## Why the Scream-P100 `ink2` engine

| | llama.cpp (same cards) | **ink2** |
| --- | --- | --- |
| Fresh writing, DSpark drafts | ~13 tok/s | **~91–97 tok/s** |
| Reading a 4k prompt | ~143 tok/s | **~1,031 tok/s** |
| Context | 32k measured | **256k / 512k** |
| Whole model in VRAM | no | **yes (8.9 GB/card)** |

Long Three.js scene generation (30k–120k output tokens) is exactly where this
wins: ink2 reads/writes fast and keeps a 256k+ window, so the whole HTML scene
stays in context without hitting the 64k ceiling CCORE saw with llama.cpp.

## Engine caveat — which weights it loads

`ink2`'s GGUF reader hard-accepts only **NVFP4 / Q8_0 / Q4_0 / IQ4_NL / IQ3_XXS /
F16/F32** tensor types, and its agent-images check requires the `inkling2_loop`
architecture with Inkling-2-Mini's exact geometry. So:

- **This project serves the engine-native recipe**: Xylolabs's NVFP4 + Q8_0 GGUF
  + the DSpark drafter (the validated upstream layout).
- To run the **3D-Coder fine-tune weights** through `ink2`, use CCORE's **Q8_0**
  GGUF (or re-export to NVFP4) — Q4_K_M is rejected by the engine's reader.

## What makes this run on Kaggle (T4, sm_75)

The notebook clones Scream-P100 (pinned), **recompiles `ink2_v1` for sm_75**,
builds the CPU tokenizer pieces, downloads the model + drafter (+ mmproj), runs
`ink2_server.py`, and publishes the standard two Cloudflare tunnels.

## Quick start

```bash
./ctr.sh push                              # push the notebook to Kaggle
../bin/cluster inkling-2-mini-3d-coder up  # wait for the tunnel URL
../bin/cluster inkling-2-mini-3d-coder chat \
  "Build a voxel red panda scene in a Three.js HTML file."
../bin/cluster inkling-2-mini-3d-coder agent
../bin/cluster inkling-2-mini-3d-coder stop
```

Suggested system prompt for scene generation (matches CCORE's training):

```
Use only the Three.js core ES module from
https://cdnjs.cloudflare.com/ajax/libs/three.js/0.160.0/three.module.min.js.
Do not import addons or legacy examples/js paths; implement any camera controls
directly inside the HTML.
```

## Stopping

```bash
./ctr.sh stop
```
