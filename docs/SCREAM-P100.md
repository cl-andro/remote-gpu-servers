# Scream-P100 — bundled engine clone and what it can/can't run here

[← back to the collection](../README.md)

The upstream project **`Megla123/Scream-P100`** (MIT) is cloned into the repo
root as **`Scream-P100/`** and is **git-ignored** (20 MB checkout; re-clone
with `git clone https://github.com/Megla123/Scream-P100.git Scream-P100`).
It is a *separate engine tree*, so none of the existing notebooks import it
and nothing here breaks if you delete the folder.

Upstream README (bundled): `Scream-P100/README.md`. Pinned checkout:
`30b2b8ef9d28c142988cacba395bcbb926a91959`.

## What it is

Four hand-written CUDA engines, each targeting **two Tesla P100 16 GB
(sm_60)** on PCIe 3.0 x16, served through Strata v0.2.9's OpenAI-compatible
server:

| Engine | Build | Model | Upstream speed (2×P100) |
| --- | --- | --- | --- |
| `strata-split-2` / **q35** | `MODEL=q35 bash build.sh` | Qwen4-35B-A3B, UD-Q4_K_XL | 145 write / 1,681 read tok/s, 768k ctx, 64 GB RAM |
| **q4e** | `bash engine-q4e/build.sh` | Qwen4-35B-A3B, UD-Q4_K_XL | 145 write, 4 concurrent chats at 215 tok/s total |
| **ink2** | `engine-inkling2/build.sh` | Inkling 2 Mini, NVFP4 | 81–97 write / 1,031 read, 256k–512k ctx, model in VRAM |
| `strata-split-2` (default) | `bash build.sh` | Qwen3.8-Flash-Next 125B, IQ3_S / UD-Q4_K_XL | 55–73 write / 958–1,012 read, 512k ctx, 64–96 GB RAM |
| `strata-split-2` (default) | `bash build.sh` | Edge0-145B NVFP4 | 55 write / 691 read, 512k ctx, 96 GB RAM |
| `engine-hy4` (branch `hy4-test`) | — | Tencent Hy4 flash IQ3_XXS | 27–28 write / 337–442 read, 64k ctx |

For comparison, llama.cpp on the same two P100s writes Qwen4-35B-A3B at
42 tok/s and reads at 554; Inkling 2 Mini at 13 and 143.

## Why it cannot run on Kaggle accelerators as-is

| Requirement | Scream-P100 | Kaggle |
| --- | --- | --- |
| GPU arch | **sm_60** (Pascal P100), CUDA 12.x (CUDA 13 dropped sm_60) | T4 = **sm_75**, P100 shape = **1 × 16 GB** |
| Card count | **2** for every documented tier (q35, q4e, ink2, split) | T4 shape is 2 cards but 2 × 16 GB; P100 shape is 1 card |
| Host RAM | 64 GB for q35/q4e/Flash-Next; 96 GB for Edge0-145B and 512k Flash-Next | ~29–30 GB |
| Smallest q35 RAM tier | 30 GB **and** 2 cards, only with `UD-IQ4_XS`, `--ctx 262144`, `FNX_ARENA=0`, `FNX_EXPERT_RAM_GIB=off` | 1 card only |

`ink2` is the only engine with a **single-card** build (`ink2_1c`), but it is
still compiled `-arch=sm_60` and its `gguf_min` GGUF reader accepts only
F32/F16/BF16/I32/Q4_0/Q8_0/IQ4_NL/IQ3_XXS/NVFP4 tensors.

**Conclusion:** the bundled clone is reference material, not a served engine.
On Kaggle, Qwen4-35B-A3B and Inkling 2 Mini run through llama.cpp instead.

## Model ↔ engine ↔ this collection

| Model | Best engine (upstream) | Project here | Engine actually used |
| --- | --- | --- | --- |
| Qwen4-35B-A3B | q35 / q4e (2×P100, 64 GB) | [`qwen4-35b-a3b`](../qwen4-35b-a3b/) | **llama.cpp** `b13045`, UD-IQ2_XXS |
| Inkling 2 Mini (CCORE 3D-Coder) | ink2 | [`inkling-2-mini-3d-coder`](../inkling-2-mini-3d-coder/) | **ink2**, rebuilt `sm_75` on T4 |
| Inkling 2 Mini (uncensored) | ink2 | [`inkling-2-mini-uncensored`](../inkling-2-mini-uncensored/) | **ink2**, rebuilt `sm_75` on T4 |
| Inkling 2 Mini (Caveling GSQ/RCO quant) | ink2 *rejects the file* (Q5_K + IQ1/IQ2/IQ3 mix) | [`inkling-2-mini-caveling`](../inkling-2-mini-caveling/) | **llama.cpp** `b13045` |
| Caveling-2-Mini NVFP4 original | — (needs sm_100) | [`inkling-2-mini-caveling`](../inkling-2-mini-caveling/) | not runnable on T4 |
| Qwen3.8-Flash-Next 125B / Edge0-145B | strata-split-2 | — | does not fit (64–96 GB RAM) |
| Hy4 flash | engine-hy4 (branch) | — | does not fit (64k/96 GB RAM) |

## ink2 type support (why Caveling cannot use it)

`Scream-P100/engine-inkling2/src/gguf_min.cpp` maps GGML types to CUDA
kernels for: `F32, F16, BF16, I32, Q4_0, Q8_0, IQ4_NL, IQ3_XXS, NVFP4`.
The Caveling `IQ3_XXS-attnQ8_0` file also carries `Q5_K` (`output.weight`),
`IQ1_S`, `IQ2_XXS/XS/S`, `IQ3_S` and `type42` tensors, so the loader stops at
the first unsupported block type. Names are not the check — headers are.

## If you have real P100 hardware

```bash
cd Scream-P100
bash setup.sh                 # CUDA 12.x + build deps
MODEL=q35 bash build.sh       # build/split/strata-split-2
MODEL=q35 bash run.sh         # serves on :8080, OpenAI-compatible
```

Then point `bin/cluster` at it with `__STATIC_URL__` (see
`lib/cells.py` for the static-URL path) or use the upstream `run.sh` directly.
Read `Scream-P100/docs/GUIDE.md` first — RAM tier and model file must match.
