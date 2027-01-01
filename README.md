# Remote GPU Servers

© 2026 CL-Andro / Mohammad Zaid — All Rights Reserved.

All source code, training datasets, documentation, and associated materials in
this repository are the exclusive intellectual property of CL-Andro / Mohammad
Zaid. Unauthorized copying, modification, redistribution, or commercial use — in
whole or in part — without prior written consent is strictly prohibited.

---

Runnable, self-contained configs that stand up **LLM inference servers on
remote GPUs** (Kaggle, etc.) and let you **drive them from your own PC** — with
no local downloads, no large datasets, and no paid hosting.

Every model lives in its own folder holding just a `kernel_config.py` (the
model, quantization, context, ports), a generated `notebook.ipynb`, a
`kernel-metadata.json`, a `ctr.sh` wrapper, and a README. All of the machinery —
notebook generator, lifecycle driver, HTTP client, and the `cluster` agent CLI —
is shared under [`lib/`](lib/) and [`bin/`](bin/), so adding a new model means
writing one config file and running one command.

## Projects

All of these target **Kaggle T4 x2** (32 GB VRAM total, ~29 GB RAM, 12 h
sessions, ~30 GPU-h/week). Sizes are the quantized GGUF weights.

### 🎨 Image Generation
| Project | Model | Type | Size | Steps / Ctx | Best for |
| --- | --- | --- | --- | --- | --- |
| [`ideogram-4.6-dev/`](ideogram-4.6-dev/) | Ideogram 4.6 Dev | 9B DiT (fp8) | 21 GB | 28 steps | 🎨 Best-in-class text rendering, native 4K, precise edit, graphic design |
| [`z-image-turbo/`](z-image-turbo/) | Z-Image-Turbo (Alibaba) | 6B S3-DiT (BF16) | 12.0 GB | 8 steps | ⚡ Ultra-fast photorealism, world leader thumbnails & bilingual text |
| [`flux1-schnell/`](flux1-schnell/) | FLUX.1-schnell | 12B MMDiT (GGUF Q4_K_S) | 6.3 GB | 4 steps | SOTA photorealistic diffusion transformer |
| [`omnigen/`](omnigen/) | OmniGen-v1 (BAAI) | 3.8B Unified Multimodal | 7.7 GB | 30 steps | 🏆 Multi-subject thumbnails, reference photo composition |
| [`janus-pro-7b/`](janus-pro-7b/) | Janus-Pro-7B (DeepSeek) | 7B Unified Multimodal | 14.0 GB | DeepSeek | Instruction-driven visual generation & multimodal reasoning |
| [`sdxl-turbo/`](sdxl-turbo/) | SDXL-Turbo | 3.5B ADD (FP16) | 6.0 GB | 1 step | Instant real-time text-to-image (~1.5s/img) |

### 🎬 Video Generation (image-to-video)
| Project | Model | Type | Size | Frames / Steps | Best for |
| --- | --- | --- | --- | --- | --- |
| [`sana-wm-bidirectional/`](sana-wm-bidirectional/) | SANA-WM bidirectional (Efficient-Large-Model) | 1.6B DiT world model Stage-1 (DiT 10.65 GB + VAE 2.44 GB, refiner skipped) | 13.1 GB | 81 / 40 | 🎥 6-DoF camera-controlled 704×1280 clips from a still image (WASD/IJKL DSL or c2w `.npy`) |

### 🎨 Stable Diffusion Checkpoints (stable-diffusion.cpp)
| Project | Model | Base | Size | Steps | Best for |
| --- | --- | --- | --- | --- | --- |
| [`dreamshaper-8/`](dreamshaper-8/) | DreamShaper 8 | SD 1.5 | 2.1 GB | 20 | General purpose, fantasy, art |
| [`cyberrealistic-v8/`](cyberrealistic-v8/) | CyberRealistic V8 | SD 1.5 | 2.0 GB | 20 | Photorealistic, portraits, low VRAM |
| [`juggernaut-xl-v9/`](juggernaut-xl-v9/) | Juggernaut XL v9 Lightning | SDXL | 7.1 GB | 4 | High-quality photorealism, 4-step |
| [`sd-checkpoint/`](sd-checkpoint/) | Generic (any .safetensors/.ckpt) | SD 1.5 / SDXL | Variable | Configurable | Custom checkpoints from HF |

### 💻 Coding Specialists
| Project | Model | Type | Size | Context | Best for |
| --- | --- | --- | --- | --- | --- |
| [`qwen3-coder-30b/`](qwen3-coder-30b/) | Qwen3-Coder-30B-A3B | MoE 30B / 3.3B active | 17.7 GB | 65k | 🏆 Flagship agentic coding — highest throughput |
| [`flint-v1.1/`](flint-v1.1/) | Flint 1.1 (Recursive) | MoE 40B / 2.5B active, SWA+full (IQ4_XS) | 21.3 GB | 256k | 🏆 Coding agent: 91.5% SWE-bench Pro v2, 76.6% Verified, 64.5% Terminal-Bench 2.1 |
| [`qwen2.5-coder-32b/`](qwen2.5-coder-32b/) | Qwen2.5-Coder-32B | Dense 32B (Q4_K_M) | 18.5 GB | 32k | 🧠 Heavyweight coding leader (beats GPT-4o on HumanEval) |
| [`qwen2.5-coder-14b/`](qwen2.5-coder-14b/) | Qwen2.5-Coder-14B | Dense 14B (Q4_K_M) | 8.4 GB | 65k | 🚀 Fast refactoring, test gen & API development |
| [`devstral-small-2/`](devstral-small-2/) | Devstral-Small-2-24B | Dense 24B (Q4_K_M) | 14.5 GB | 65k | Coding agent, straightforward dense runtime |
| [`ccore-web-coder-4b/`](ccore-web-coder-4b/) | CCORE Web Coder 4B | Dense 4B (Q8_0) | 4.5 GB | 32k | 🌐 Web dev: React, slides, pages from briefs |

### 🔬 Reasoning & Mathematics
| Project | Model | Type | Size | Context | Best for |
| --- | --- | --- | --- | --- | --- |
| [`deepseek-r1-14b/`](deepseek-r1-14b/) | DeepSeek-R1-Distill-14B | Dense 14B (Q4_K_M) | 8.4 GB | 32k | Advanced math & algorithmic reasoning (`think` CoT) |
| [`deepseek-r1-8b/`](deepseek-r1-8b/) | DeepSeek-R1-Distill-8B | Dense 8B (Q4_K_M) | 4.6 GB | 32k | Ultra-fast low-latency chain-of-thought logic |
| [`dory-2.0-4b/`](dory-2.0-4b/) | NVIDIA Nemotron Labs Dory2.0-4B | Looped hybrid GDP+attention 4B (BF16 GGUF) | 8.2 GB | 256k | 🔁 Elastic latent recurrence (1–4 loops, default 2), 65.5% SWE-bench Verified at K=4, fewer reasoning tokens |
| [`puli-1.5-30b/`](puli-1.5-30b/) | Loyal Puli 1.5 30B (Loyal AI) | Ternary Muse Glimmer 1.5 30B, text-only (Q4_K_M) | 16.9 GB | 131k | 🔁 Loyal's ternary build of Muse Glimmer 1.5; thinking + tool calls, temp 1.0/top-p 0.95/top-k 64 (NAL license) |
| [`phi-4-14b/`](phi-4-14b/) | Phi-4 (Microsoft) | Dense 14B (Q4_K_M) | 8.3 GB | 16k | Academic STEM, physics, calculus & analytical Q&A |
| [`saluki/`](saluki/) | Underdog-Saluki-27B-1.0 | Dense 27B (IQ2-mix) | 7.9 GB | 32k | Proven reasoning baseline with deep domain memory |

### 📄 OCR, Vision & Document AI
| Project | Model | Type | Size | Context | Best for |
| --- | --- | --- | --- | --- | --- |
| [`nemotron-3.5-bolt-74b/`](nemotron-3.5-bolt-74b/) | Nemotron-3.5-Bolt-74B-A9B (NVIDIA) | Mamba2-Transformer MoE 74B / 9B active + vision | 22.1 GB | 32k | ⚡ Hybrid MoE flagship: agentic tool use, vision, terminal & coding |
| [`qwen3.8-flash-next/`](qwen3.8-flash-next/) | Qwen3.8-Flash-Next (Alibaba) | MoE 125B / 6B active + vision (REAP25 UD-IQ4_XS) | 18.9 GB | 32k (256k native) | 🚀 Qwen4 preview: hybrid QSA + GDN linear attention, deep reasoning & vision |
| [`agnes-3.1-flash/`](agnes-3.1-flash/) | Agnes 3.1 Flash (Agnes AI) | Sparse MoE 42B / 4.4B active + vision + 20B PLE on host (QM-IQ4_XS-2bitPLE) | 23.7 GB + 5.8 GB host | 32k (1M native) | 🧠 Agentic coding + reasoning + vision: DeepSWE 1.1 73.5, GPQA-D 85.9, HLE-D 23.8 |
| [`qwen3.8-27b/`](qwen3.8-27b/) | Qwen3.8-27B (Alibaba) | Dense 27B + vision (UD-Q4_K_XL) | 18.5 GB | 32k | 👁️ Hybrid linear-attention dense vision-language & reasoning |
| [`daisyrose-27b/`](daisyrose-27b/) | DaisyRose-27B (RadixArk) | Dense 27B + vision (Q4_K_XL) | 18.6 GB | 64k | 🏆 RL-trained reasoning, coding, agent tasks, vision |
| [`inkling-2-mini/`](inkling-2-mini/) | Inkling-2-Mini (Thinking Machines) | Looped MoE 26B / 3.4B active + vision (UD-Q4_K_XL) | 17.6 GB | 1M | 🧠 Looped MoE, 48 layer applications, SOTA coding/agent |
| [`inkling-2-mini-uncensored/`](inkling-2-mini-uncensored/) | Inkling-2-Mini-Uncensored (Abiray) | Looped MoE 26B via Scream-P100 `ink2` engine (NVFP4+Q8_0) | 17.6 GB | 256k | 🔓 Abliterated, 0/32 refusals, ~91–97 tok/s on the `ink2` engine |
| [`inkling-2-mini-3d-coder/`](inkling-2-mini-3d-coder/) | Inkling-2-Mini-3D-Coder (ccore) | Looped MoE 26B via Scream-P100 `ink2` engine (NVFP4+Q8_0) | 17.6 GB | 256k | 🧊 Three.js scene generation, ~35% fewer output tokens |
| [`inkling-2-mini-caveling/`](inkling-2-mini-caveling/) | Inkling-2-Mini-Caveling GSQ/RCO (jimbothigpen, base `caveman-so/caveling-2-mini`) | Looped MoE 26B + vision + DSpark (IQ3_XXS, llama.cpp) | 10.9 GB | 32k | 🔁 GSQ+RCO requant of Inkling 2 Mini; NVFP4 original needs Blackwell |
| [`granite-docling-v2/`](granite-docling-v2/) | Granite-Docling-V2 (IBM) | 2.68B VLM → DocLang (vLLM nightly) | 5.4 GB | 32k | 📄 Page image/PDF → DocLang XML → Markdown, tables, formulas |
| [`sensenova-decision-4b/`](sensenova-decision-4b/) | SenseNova-Decision-4B (SenseNova) | 4B multimodal structured decision model (single-file GGUF) | 9.1 GB | 262k | 🎯 One-pass JSON decisions: choice / score / yes-no / bbox / temporal grounding over text, images, video (not chat) |
| [`sensenova-loop-9b/`](sensenova-loop-9b/) | SenseNova-Loop-9B (SenseNova) | Looped 9B + vision (Q4_K_M) | 5.5 GB | 512k | 🔄 Looped architecture, 56 layer executions, 3D/SVG/web gen |
| [`qwen2.5-vl-7b/`](qwen2.5-vl-7b/) | Qwen2.5-VL-7B-Instruct | 7B + mmproj F16 | 5.6 GB | 32k | Scanned documents, OCR, charts & screen grounding |
| [`minicpm-v-2_6/`](minicpm-v-2_6/) | MiniCPM-V-2.6 | 8B + mmproj F16 | 5.3 GB | 32k | High-res table extraction & multi-image comparison |
| [`muse-glimmer-30b/`](muse-glimmer-30b/) | Muse-Glimmer-30B | Dense 30B + vision + draft | 19.8 GB | 65k | Dense multimodal reasoning + speculative decoding |
| [`muse-glimmer-1.5-30b/`](muse-glimmer-1.5-30b/) | Muse-Glimmer-1.5-30B (Meta) | Dense 30B + vision + DFlash-2 drafter (UD-Q4_K_XL) | 19.2 GB | 256k (1M native) | 🆕 Newer dense VLM: video input, controllable reasoning effort |
| [`wepocket-1.0-4b/`](wepocket-1.0-4b/) | WePocketModel-1.0-4B (Tencent WeChat AI) | Dense 4.2B hybrid (SSM+full attn) + CLIP vision tower (Q4_K_M) | 3.1 GB | 131k (256k native) | 📱 One model, three tasks: image Q&A/OCR, 2048-d multimodal embeddings (MRL) & structured decisions |

### 🛠️ Agentic Tool-Use & Long Context
| Project | Model | Type | Size | Context | Best for |
| --- | --- | --- | --- | --- | --- |
| [`ternary-bonsai-2.5-27b/`](ternary-bonsai-2.5-27b/) | Ternary-Bonsai-2.5-27B (Prism ML) | Ternary 27B (Q2_0) | 7.5 GB | 131k | 🏆 FP16-level agentic tool calling (77.2), 90% FP16 coding, 1.76 bits/w |
| [`ternary-bonsai-2.5-27b-uncensored/`](ternary-bonsai-2.5-27b-uncensored/) | Ternary-Bonsai-2.5-27B Uncensored (AtomicChat) | Ternary 27B (PTQ1_0) | 6.0 GB | 131k | 🔓 Uncensored variant, same ternary efficiency, 81.2% MMLU |
| [`gemma-4-31b-heretic/`](gemma-4-31b-heretic/) | Gemma 4 31B Heretic (coder3101) | Dense 31B (i1-Q4_K_M) + vision | 19.4 GB | 131k | 🔓 Uncensored, i1 quants, vision, reasoning modes |
| [`qwen3.8-40b-heretic/`](qwen3.8-40b-heretic/) | Qwen 3.8 40B Heretic (DavidAU) | Dense 40B (i1-Q3_K_S) + vision | 18.1 GB | 131k | 🔓 Uncensored, 27 reasoning modes, creative writing |
| [`ripple-65b-abliterated/`](ripple-65b-abliterated/) | Ripple 65B Abliterated (OrcaRouter) | Dense 65B (Mix-3bit) | 24.0 GB | 131k | 🔓 Abliterated, mixed-precision, agentic coding |
| [`hermes-3-8b/`](hermes-3-8b/) | Hermes-3-Llama-3.1-8B | Dense 8B (Q4_K_M) | 4.6 GB | 32k | Autonomous agents, structured JSON & tool calling |
| [`gpt-oss-20b/`](gpt-oss-20b/) | gpt-oss-20b | MoE 21B / 3.6B active | 12.1 GB | 65k | Lightweight MoE agentic loop, low memory footprint |
| [`nemotron-3.5-lightning-30b/`](nemotron-3.5-lightning-30b/) | Nemotron-3.5-Lightning-30B-A3B (NVIDIA) | Mamba-2 + MoE 30B / 3B active (Q4_0) | 18.9 GB | 32k (1M native) | ⚡ Fast hybrid MoE: reasoning, tool use & long context |
| [`nemotron-labs-cascade-3-30b-a3b/`](nemotron-labs-cascade-3-30b-a3b/) | Nemotron-Labs-Cascade-3-30B-A3B (NVIDIA) | Mamba-2 + MoE 30B / 3B active (LayerFit-IQ4_NL) | 18.0 GB | 256k (1M native) | 🏆 Agentic coding & tool use: 79.2 SWE Pro V2-Hard, 85.3 Terminal Bench 2.1 |
| [`minicpm5-15b-a2.5b/`](minicpm5-15b-a2.5b/) | MiniCPM5-15B-A2.5B (OpenBMB) | MoE 15B / 2.5B active, gated attention (Q8_0) | 16.0 GB | 256k (512k native) | 📱 On-device agent: IMO/CMO gold-level math, tool use, coding, long context |
| [`mistral-nemo-12b/`](mistral-nemo-12b/) | Mistral-Nemo-Instruct | Dense 12.2B (Q4_K_M) | 7.0 GB | 65k | 128k long-doc synthesis & Tekken multilingual tokenizer |
| [`diffusiongemma-26b-a4b/`](diffusiongemma-26b-a4b/) | DiffusionGemma-26B-A4B (Google) | Diffusion MoE 26B / 3.8B active (Q4_K_M) | 16.8 GB | 16k (256k native) | ⚡ Block diffusion: 256-token canvas denoised 48 steps (llama.cpp fork build), MoE efficiency |
| [`qwen3.6-35b-a3b/`](qwen3.6-35b-a3b/) | Qwen3.6-35B-A3B (Alibaba) | MoE 35B / 3B active + vision (UD-Q3_K_M) | 17.5 GB | 131k (256k native) | 🏆 Newest Qwen MoE, vision, tool calling, agentic workflows |
| [`qwen4-35b-a3b/`](qwen4-35b-a3b/) | Qwen4-35B-A3B (Alibaba) | MoE 35B / 3B active + vision (UD-IQ2_XXS, 2 shards) | 23.4 GB | 32k | 🆕 Qwen4 MoE on llama.cpp `b13045` (`qwen4exp`); 2-shard download |
| [`qwen4-35b-a3b-uncensored/`](qwen4-35b-a3b-uncensored/) | Qwen4-35B-A3B Uncensored (AtomicChat) | MoE 35B / 3B active + vision (AD-IQ2_XXS, abliterated) | 23.1 GB | 256k | 🆕 Refusal-ablated (0/20 EN, 0/20 XSTest), single-file GGUF |
| [`qwen4-35b-a3b-ud-q2-k-xl/`](qwen4-35b-a3b-ud-q2-k-xl/) | Qwen4-35B-A3B UD-Q2_K_XL (Unsloth Dynamic v3.5) | MoE 35B / 3B active + vision (2 shards) | 16.2 GB GPU + 11.5 GB host PLE | 256k | 🆕 Higher-fidelity Dynamic v3.5 quant of Qwen4; tighter VRAM than `UD-IQ2_XXS` |
| [`agent-venus-35b-a3b/`](agent-venus-35b-a3b/) | Agent-Venus-35BA3B (inclusionAI) | MoE 35B / 3B active + vision (Xylolabs IQ4_XS) | 18.9 GB GPU + 11.5 GB host PLE | 128k | 🏆 Agentic Qwen4 fine-tune: MCP-Atlas 85.7, OSWorld-Verified 83.1, tools + vision + CUA |
| [`looped-qwen3.8-27b/`](looped-qwen3.8-27b/) | Looped-Qwen3.8-27B (sliderforthewin) | Frozen 27B + looped gated-workspace adapter, **vLLM plugin** | 48 GB+ VRAM | 80k | 🔁 Inkling-style looping on Qwen (⚠️ needs 48 GB+ VRAM; not runnable on T4) |

> Adding another model is a folder with a `kernel_config.py`, a
> `kernel-metadata.json`, and a `ctr.sh` wrapper — copy any project folder and
> edit the config.
>
> **Tip:** You can also override any configuration parameter on the fly without
> editing files (e.g. `__CTX__=32768 ./ctr.sh push` or `__MODEL_FILE__="...IQ4_XS.gguf" ./ctr.sh push`).

## The `cluster` CLI (agent mode)

The raw HTTP client is fine for one-shot prompts, but a terminal chat is
awkward for real work: hard to edit, hard to pipe into a repo, no file edits.
So this repo ships **`bin/cluster`**, which points the open-source
[opencode](https://opencode.ai) agent at a project's tunnel:

```bash
./bin/cluster list                     # projects + live session status
./bin/cluster qwen3-coder-30b up       # push the kernel, wait for the URL
./bin/cluster qwen3-coder-30b agent    # launch the agent against the model
```

`agent` writes a per-project `opencode.json` (an OpenAI-compatible provider
named `cluster` pointing at `…/v1`) and launches `opencode` with it. You get a
full TUI — editable multi-line input, sessions, file reads/writes, and tool
use — backed by the remote GPU.

opencode is **not vendored** here: the launcher uses whatever `opencode` is on
your `PATH`, so it tracks upstream automatically. Install it with:

```bash
npm i -g opencode-ai        # or: brew install sst/tap/opencode
```

Any other OpenAI-compatible client works too — point it at `"$(cat
<project>/url.txt)/v1"`.

## How the pattern works

```
   your PC                    remote GPU host                    internet
 ┌────────────┐  push kernel ┌──────────────────────────┐
 │ bin/cluster│ ───────────► │ hosts the notebook/kernel│
 │ ctr.sh     │              │  ├─ download weights     │
 │ cluster.py │              │  ├─ run llama-server     │
 └─────┬──────┘              │  └─ open public tunnels  │
       │  HTTPS              └────────────┬─────────────┘
       └─────────────────────────────────►│ tunnel URL
                                          ▼
                             chat tunnel  (8080)  → llama-server
                             control tunnel (8081) → stop endpoint
```

1. **Push** the generated notebook to the remote host (from your PC).
2. The host **downloads the weights and starts `llama-server`** there.
3. **Two** Cloudflare quick tunnels publish it: one for the OpenAI-compatible
   API, one for a tiny control server.
4. Your PC talks to the chat tunnel over plain HTTP. To finish, the control
   tunnel ends the session so the GPU is released.

Nothing heavy ever touches your machine.

### Block-diffusion runtime (DiffusionGemma)

`diffusiongemma-26b-a4b/` is the one model upstream llama.cpp **cannot** load: its
GGUF reports the architecture `diffusion-gemma`, which only exists in an open PR
(ggml-org/llama.cpp#24427). That project therefore runs a different cell set
(`lib/diffusion_cells.py`) which:

1. **clones the fork** (`lnigam/llama.cpp`, branch `nvidia-diffusion-gemma`,
   pinned commit `dd0cf04`) and builds it with CUDA for sm75 (dual T4);
2. serves **`llama-diffusion-gemma-server`** — the same fork's
   OpenAI-compatible server, exposing `/v1/chat/completions`, `/v1/completions`,
   `/v1/models`, `/health`, `/props`, `/metrics`, `/slots`;
3. keeps the **same two cloudflared tunnels, same stop/control flow and same
   `bin/cluster` commands** as every other project.

Generation is not autoregressive: each request denoises a fixed 256-token canvas
(48 steps by default, `__DIFF_STEPS__`) against the cached prompt prefix, so
`__CTX__` only has to cover the prompt plus a few canvases. `--diffusion-canvas`
does **not** exist on any llama.cpp build — canvas width is fixed at 256.

Roll it forward by bumping `__DIFF_COMMIT__` / `__DIFF_REF__` in
`diffusiongemma-26b-a4b/kernel_config.py` (or `DEFAULTS_DIFFUSION` in
`lib/make_kernel.py`); switch GPU families by editing `__CUDA_ARCHS__`.

### Scream-P100 `ink2` runtime (Inkling 2 Mini)

`inkling-2-mini-uncensored/` and `inkling-2-mini-3d-coder/` run on the
**Scream-P100 `ink2` engine** (`lib/ink2_cells.py`), a bespoke CUDA engine
(not llama.cpp, not Strata) written for Inkling 2's looped MoE. Upstream llama.cpp
decodes Inkling at ~13 tok/s on two 16 GB cards; `ink2` keeps the whole model in
VRAM and writes at ~91–97 tok/s with DSpark drafts. Its GGUF reader only accepts
the **NVFP4 / Q8_0 / Q4_0 / IQ4_NL / IQ3_XXS / F16 / F32** tensor types, so the
fine-tune K-quant GGUFs cannot load through it — these projects serve the
engine-native Xylolabs NVFP4+Q8_0 layout and link the fine-tunes' Q8_0 exports.

Because `ink2` ships prebuilt only for P100 (sm_60), the notebook **rebuilds it
for Kaggle's T4 (sm_75)** with the notebook's own `nvcc`, then serves the same
OpenAI-compatible API, Cloudflare tunnels and `bin/cluster` flow as every other
project.

`looped-qwen3.8-27b/` runs on **vLLM + the `vllm_looped_qwen38` plugin**
(`lib/vllm_cells.py`) — there is no GGUF for it, and its frozen 27B base needs
48 GB+ VRAM, so it is **not runnable on Kaggle T4** (fails fast with a clear
message; see its README for the hardware requirement).

### SANA-WM world-model runtime (image-to-video)

`sana-wm-bidirectional/` is a **video generator**, not a chat model
(`lib/sana_wm_cells.py`). It clones [`NVlabs/Sana`](https://github.com/NVlabs/Sana)
pinned to the SANA-WM initial-release commit (`40151c81`, the code the
`multimodalart/sana-wm` Space vendors), installs the Space's deps (mmcv 1.7.2
with `--no-build-isolation`, a stubbed flash-attn, pi3 for intrinsics), and
downloads **only the Stage-1 artefacts** (DiT 10.65 GB + LTX-2 VAE 2.44 GB) —
the ~84 GB refiner sub-tree is skipped because it cannot fit two T4s. It then
builds `SanaWMPipeline(..., refiner=None, offload_vae=True)` (gemma text
encoder moved to GPU 2 when a second card is present) and serves a job-based
video API: `POST /v1/videos/generations`, `GET /v1/videos/{id}`,
`GET /video/{id}.mp4`, `/v1/videos/last`, plus a WASD/IJKL web UI, behind the
standard two Cloudflare tunnels.

Drive it from your PC with the new `video` subcommand:

```bash
../bin/cluster sana-wm-bidirectional up
../bin/cluster sana-wm-bidirectional video \
  "slow dolly-in through a misty forest" \
  --image photo.png --action w-40,jw-24,w-40 -o clip.mp4
```

### Multi-shard llama.cpp runtime (Qwen4-35B-A3B, Caveling)

`qwen4-35b-a3b/` and `inkling-2-mini-caveling/` use the standard llama.cpp
cells with `__LLAMA_BUILD__=b13045`, the first build carrying the
`qwen4exp` and `inkling2_loop` architectures. The newer
`qwen4-35b-a3b-ud-q2-k-xl/` and `agent-venus-35b-a3b/` use `b13879` (also
carries `qwen4exp`/PLE fixes with prebuilt CUDA 12.8 assets). Qwen4's
two-shard GGUFs name shard 1 in `__MODEL_FILE__` and shard 2 in
`__EXTRA_MODEL_FILES__`; the download cell fetches both, while llama-server is
pointed at shard 1 only and loads the sibling by itself. `agent-venus-35b-a3b`
uses a single-file GGUF with the PLE table inside (kept in host RAM
automatically for `qwen4exp`).

| Project | File | Why this quant |
| --- | --- | --- |
| `qwen4-35b-a3b` | `UD-IQ2_XXS` 11.88 + 11.52 GB | `IQ3_S` (29.8 GB) leaves no room for a 32k KV cache on 32 GB |
| `qwen4-35b-a3b-uncensored` | `AD-IQ2_XXS` 23.14 GB (single) | Abliterated, 0/20 refusals, single-file (no multi-shard needed) |
| `qwen4-35b-a3b-ud-q2-k-xl` | `UD-Q2_K_XL` 16.16 + 11.52 GB | Dynamic v3.5; ~4 GB more GPU trunk than `UD-IQ2_XXS`, still fits 256k with `q8_0` KV |
| `agent-venus-35b-a3b` | `IQ4_XS` 31.58 GB (single; 18.92 GB on-card) | Agentic Qwen4 fine-tune; best quality/headroom trade-off on 2×T4 (89.56% top-1) |
| `inkling-2-mini-caveling` | `IQ3_XXS-attnQ8_0` 10.87 GB | `ink2` rejects the file's Q5_K/IQ1_S/IQ2/IQ3_S/type42 tensors |

The Caveling base model `caveman-so/caveling-2-mini` is NVIDIA modelopt
**NVFP4**, which requires Blackwell (sm_100+); Kaggle T4 is sm_75, so only the
GGUF conversions are served.

### Granite-Docling-V2 runtime (vLLM nightly + DocLang)

`granite-docling-v2/` is a **document converter**, not a chat model
(`lib/docling_cells.py`, model type `docling`). It installs vLLM's nightly
wheel with `transformers==5.23.0`, serves
`ibm-granite/granite-docling-v2-2b` with `--model-impl transformers` on a
single T4 (`--dtype float16`, 32k context, MTP drafter with automatic
fallback) and exposes the normal OpenAI endpoint. The reply is **DocLang**
XML; the new `docling` CLI subcommand posts a page image or PDF page and
converts the DocLang to Markdown via `docling-core`:

```bash
../bin/cluster granite-docling-v2 docling page.png -o page.md
../bin/cluster granite-docling-v2 docling report.pdf --page 3 --prompt '<doclang> [<table>]'
../bin/cluster granite-docling-v2 docling page.png --raw
```

### SenseNova-Decision-4B runtime (structured decisions, not chat)

`sensenova-decision-4b/` is a **4B multimodal decision model**
(`lib/decision_cells.py`, model type `decision`), not an autoregressive chat
model. The serve cell builds `sensenova-decision-infer` from
`OpenSenseNova/SenseNova-Decision` at pinned commit
`6320962c3725325120cf174a84d2b77f2eb7ddbe` for sm_75 (CMake + Ninja, CUDA
12.8), downloads the official single-file `model.gguf` (9.11 GB: BF16 language
backbone + FP16 vision encoder + decision heads), and runs the upstream Python
HTTP server behind the same auth/stop proxy + tunnels. The split Q8/Q4 GGUFs
need the two-file CLI form and are not supported by the HTTP launcher at that
commit, so the single-file release is the default.

The API exposes `GET /health`, `GET /v1/models`, `GET /docs` and
`POST /v1/decisions` (aliases `/v1/systemone`, `/v1/decide`). A request is
`{"state": ..., "questions": {...}}` where each question is `choice`, `noul`
(yes/no), `score`, `bbox` or `temporal_grounding`; `state` can include images
or video as data URLs. The reply returns `answers` keyed by question ID, e.g.
`answers.route.choice == "review"` for the built-in routing example. Context is
capped at 262,144 tokens via `SENSENOVA_DECISION_MAX_CTX`, and `ffmpeg` is
installed for video inputs.

```bash
../bin/cluster sensenova-decision-4b decision                  # built-in example (checks route = review)
../bin/cluster sensenova-decision-4b decision my_request.json  # custom JSON file
cat my_request.json | ../bin/cluster sensenova-decision-4b decision -   # JSON from stdin
```

`agent` mode is intentionally refused for this project; point your own client
at `$URL/v1/decisions` instead.

### Loyal Puli 1.5 30B runtime (ternary Muse Glimmer 1.5, llama.cpp `b13468`)

`puli-1.5-30b/` serves `LoyalAI/Loyal-Puli-1.5-30B` — Loyal AI's ternary
build of Muse Glimmer 1.5 30B (27.85B params, 131K context, thinking + tool
calls, text only) — from `LoyalAI/Loyal-Puli-1.5-30B-GGUF`. The packed
`TQ1_G` (7.6 GB) needs a patched llama.cpp with CPU/Metal kernels only (no
CUDA), so Kaggle T4 uses the standard `Q4_K_M` GGUF (16.94 GB) on stock
llama.cpp `b13468` (prebuilt, `muse-glimmer` support; the model card tested
`b13449`, which has no published release assets). Runtime: 131,072-token
context, `q8_0` K/V KV cache with `-fa on`, layer split across both T4s
(`-ts 1,1`), batch/ubatch 512, and Puli's sampling defaults (`--temp 1.0
--top-p 0.95 --top-k 64`). Reasoning effort is controlled per request with
`chat_template_kwargs.reasoning_effort` (`low`/`medium`/`high`/`xhigh`).

### Agnes 3.1 Flash runtime (PLE host offload, llama.cpp `b13879`)

`agnes-3.1-flash/` serves `Agnes-AI/Agnes-3.1-Flash` (42B total / 4.4B active
MoE + 20B per-layer n-gram embedding table + vision + 1M native context) from
`qmint-ai/Agnes-3.1-Flash-GGUF` with llama.cpp `b13879` (prebuilt CUDA 12.8
asset; includes PR #34916 PLE fixes, qmint-verified at `1d113fe`). The default
`QM-IQ4_XS-2bitPLE` splits into a 23.69 GB trunk shard (GPU VRAM) and a
5.76 GB PLE shard pinned to host RAM with `-ot per_layer_token_embd=CPU`, plus
a 0.90 GB F16 mmproj from `Preyazz/Agnes-3.1-Flash-GGUF` (T4 has no native
BF16). Runtime defaults: 32,768-token context, `q8_0` KV + `-fa on`, layer
split across both T4s (`-ts 0.95,1.05`, GPU0 also hosts mmproj), batch/ubatch
512, sampler `temp 1.0 / top_p 0.95 / top_k 20 / min_p 0`. Thinking is on by
default (`reasoning_effort=xhigh`); native tool calls work through `--jinja`.
The original BF16 checkpoint (127.2 GB, ~84 GB GPU memory, ~41 GB host RAM for
the n-gram table) cannot run on Kaggle 2×T4. Other qmint tiers can be swapped
via env overrides — `QM-IQ3_S-1bitPLE` (18.64 + 2.88 GB) for more VRAM
headroom/longer context, `QM-IQ4_XS-4bitPLE` (23.69 + 11.52 GB) for best
fidelity at tighter host-RAM cost.

### Qwen4-35B-A3B UD-Q2_K_XL runtime (Unsloth Dynamic v3.5, llama.cpp `b13879`)

`qwen4-35b-a3b-ud-q2-k-xl/` serves the Unsloth Dynamic v3.5 `UD-Q2_K_XL`
quant of `Qwen/Qwen4-35B-A3B` from `unsloth/Qwen4-35B-A3B-GGUF` on llama.cpp
`b13879` (prebuilt CUDA 12.8; source-build fallback). The two shards total
27.68 GB: shard 1 (16.16 GB) holds the ~14.90 GB trunk + ~0.11 GB output head
plus a ~0.29 GB `token_embd`, while shard 2 is the 11.52 GB per-layer n-gram
table (PLE). For `qwen4exp`, `token_embd` and `per_layer_token_embd` stay in
host RAM automatically. Runtime defaults: 262,144-token context, `q8_0` K/V KV
cache with `-fa on`, layer split across both T4s (`-ts 1.05,1.0`), batch/ubatch
512, and the `mmproj-F16.gguf` (0.90 GB) vision projector. This adds ~4 GB of
on-card trunk over the existing `qwen4-35b-a3b/` project (which keeps its
`UD-IQ2_XXS` default), so 256k is the safe window; drop to 131k or use `q4_0`
KV if it is tight.

### Agent-Venus-35BA3B runtime (agentic Qwen4 + vision, llama.cpp `b13879`)

`agent-venus-35b-a3b/` serves `inclusionAI/Agent-Venus-35BA3B` (Venus Team,
Ant Group; Apache 2.0), an agentic multimodal fine-tune of Qwen4-35B-A3B for
tools, files, browsers, desktop apps and images. The upstream BF16 checkpoint
is ~112.8 GB, so this project uses Xylolabs' single-file
`Xylolabs/Agent-Venus-35BA3B-GGUF` `IQ4_XS` quant (31.58 GB total: ~18.92 GB
on-card GPU weights + ~11.52 GB host PLE table + ~0.54 GB token embedding +
~0.52 GB MTP block) on llama.cpp `b13879` (model card requires `b13681+`).
Runtime defaults: 131,072-token context, `q8_0` K/V KV cache + `-fa on`, layer
split (`-ts 0.95,1.05`, GPU0 also hosts the 0.61 GB Q8_0 mmproj), batch/ubatch
512, sampler `temp 1.0 / top_p 0.95 / top_k 20 / min_p 0`. Thinking is on by
default (`reasoning_effort=xhigh`); native tool calls work through `--jinja`.
The quant ladder also has `Q2_K_XL` (26.21 GB / 13.55 GB on-card) for longer
context and `IQ3_M`/`IQ3_S`/`IQ3_XXS` for more VRAM headroom, swappable via
`__MODEL_FILE__` + `__MODEL_SIZE_GB__` env overrides. Upstream vendor-run
capability mean 64.3 vs 57.3 for stock Qwen4-35B-A3B.

### Scream-P100 engines (bundled clone, not used by any notebook)

[`Scream-P100/`](https://github.com/Megla123/Scream-P100) is the upstream
[`Megla123/Scream-P100`](https://github.com/Megla123/Scream-P100) CUDA engine
tree, cloned at the repo root and **git-ignored**. It is a separate engine
path: no notebook imports it, so deleting it changes nothing here. Its
`strata-split-2`/`q35`/`q4e` engines need **2 × P100 (sm_60) + 64 GB RAM**
(96 GB for the 125B/145B models) and `ink2` is also built `sm_60`, so none of
them run on Kaggle T4. Engine/model matrix, speed numbers, the `ink2` GGUF
type limits, and the exact hardware each engine needs:
[`docs/SCREAM-P100.md`](docs/SCREAM-P100.md).

## Quick start

```bash
git clone git@github-third:zk-mohammad/remote-gpu-servers.git
cd remote-gpu-servers

cp .env.example .env                 # paste your Kaggle token into .env

./bin/cluster list                   # pick a project
./bin/cluster qwen3-coder-30b up     # start the remote GPU run up1 to up4 according to account number in .env
./bin/cluster qwen3-coder-30b test   # health check + sample chat
./bin/cluster qwen3-coder-30b agent  # use it as an agent (opencode)
./bin/cluster qwen3-coder-30b stop   # end the session, free the GPU
./bin/cluster qwen3-coder-30b agent --with-rea # with REA activate session command
```

Prefer the low-level driver? Every project has its own wrapper:

```bash
cd qwen3-coder-30b
./ctr.sh push     # regenerate + push the notebook, start the run
./ctr.sh url      # fetch the chat tunnel URL -> url.txt
./ctr.sh chat "Explain gated delta networks in two sentences."
./ctr.sh stop     # end the session
```

### `ctr.sh` commands

| Command | What it does |
| --- | --- |
| `push` | regenerate `notebook.ipynb` and push it, starting the run |
| `up` | `push`, then wait until the chat tunnel URL appears |
| `url` | fetch the tunnel URL from the live logs into `url.txt`; `url https://...` registers a URL copied from a manually-run interactive notebook without pushing |
| `status` | kernel run status |
| `logs` / `follow` | print recent logs / live-tail them |
| `test` | health check + a sample chat/request through the tunnel |
| `bench` | measure prefill/decode tok/s, prefix-cache and GPU offload from the server log |
| `chat` `stream` `repl` `tools` `props` `models` `slots` `tokenize` `raw` | passthrough to the stdlib client |
| `gen` • `parse` • `docling` • `tts` • `video` • `decision` | image generation / OCR / DocLang conversion / TTS / image-to-video / structured decision passthroughs (`video` needs SANA-WM, `docling` needs Granite-Docling-V2, `decision` needs SenseNova-Decision-4B) |
| `stop` | ask the kernel to exit, then wait for `COMPLETE` |
| `stop-url` | print/cache the current stop URL |
| `output` | download the run's output files |

`push` and `up` never block on or stop a live kernel. To run the same model
twice in one Kaggle account, give each copy its own kernel title in
`kernel-metadata.json` (each title is a separate Kaggle kernel slug), so one
copy's push/run never touches the other's session:

```bash
cp -r qwen4-35b-a3b-uncensored qwen4-35b-a3b-uncensored-2
# set a unique "title" (and "id") in qwen4-35b-a3b-uncensored-2/kernel-metadata.json
./bin/cluster qwen4-35b-a3b-uncensored-2 up1   # separate run on account 1
```

Pushing the same kernel slug again still replaces that slug's version on
Kaggle (Kaggle allows one session per kernel), so use distinct titles for
concurrent runs.

On a congested T4 x2 pool Kaggle can legitimately leave a batch session
`QUEUED` for hours (it is a platform-side queue, not a quota problem — CPU
kernels and interactive sessions usually start normally). `kaggle kernels logs`
can also return `HTTP 500` during those incidents; `status` still works.

Known Kaggle issue (Nov–Dec 2026): T4 x2 **batch** sessions created by
`kaggle kernels push` or web "Save & Run All" can stay `QUEUED` indefinitely
even with quota available, while an **interactive** browser session with GPU
T4 x2 starts in about a minute on the same account. The CLI push metadata is
not the cause (a manually created notebook has the same `machine_shape:
NvidiaTeslaT4` + `enable_gpu: true`, and CLI 2.2.5/2.2.6 send the same
`SAVE_AND_RUN_ALL` request). Workarounds: start the notebook interactively
from the Kaggle web UI (`Run All`), try another account (`up2`/`up3`/`up4`),
or drive an interactive session through the Kaggle session API. Do not keep
re-running `up`/`push`: each call cancels the queued version and restarts the
wait.

If you start the notebook **interactively** from the Kaggle web UI, do not run
`up`/`push` for that same kernel slug while it is live — `push` creates a new
version and cancels the active interactive session, which kills `cloudflared`
and makes its `*.trycloudflare.com` hostname return "Server Not Found"
(NXDOMAIN). Keep the keep-alive cell running, and register the URL printed in
the cell output locally with:

```bash
./bin/cluster qwen4-35b-a3b-uncensored url https://<name>.trycloudflare.com
```

## Performance on 2× T4 (why "32 GB of GPU" still feels slow)

Kaggle gives you **two 16 GB Tesla T4s**, not one 32 GB GPU. They are 2018 cards
with ~320 GB/s of HBM bandwidth each, linked only by PCIe (no NVLink), and with
`--split-mode layer` llama.cpp runs the GPUs **in series**: layer half 1 on GPU 0,
then half 2 on GPU 1, while the idle GPU waits. Decode speed is therefore bounded
by **one** GPU's bandwidth, not two.

Decoding is memory-bandwidth-bound: every generated token must read the weights
of the layers that fire. So the ceiling is roughly
`320 GB/s ÷ bytes read per token`:

| Model class (Q4) | Bytes read / token | Theoretical max | Realistic on 2×T4 |
| --- | --- | --- | --- |
| Dense 24–32B (e.g. qwen2.5-coder-32b) | ~18 GB | ~17 tok/s | **8–12 tok/s** |
| Dense 8–14B | ~5–8 GB | 40–65 tok/s | **20–35 tok/s** |
| MoE 30B / ~3B active (qwen3-coder-30b, nemotron-3.5-lightning) | ~2 GB | ~150 tok/s | **30–60 tok/s** |

If you are below that band, it is almost never "Kaggle being slow" — it is one of
the items in the checklist below. Measure first, guess second:

```bash
./bin/cluster <project> bench                # cold/warm request + long prefill
./bin/cluster <project> bench --long 16000   # what an agent session really costs
```

`bench` prints the server's own `prompt_per_second` / `predicted_per_second`, the
speculative-draft acceptance rate, and greps the llama-server log for offloaded
layers, per-GPU buffer sizes, flash-attention and allocation errors.

### Optimization checklist

1. **Everything must be in VRAM.** `bench` should show `offloaded N/N layers`.
   One layer on CPU can drop you from 40 tok/s to 3. Free VRAM by lowering
   `__CTX__`, using a smaller quant, or dropping `mmproj`.
2. **Prefer MoE with a small active count.** This is the single biggest lever:
   30B-A3B decodes 4–6× faster than a dense 32B of the same file size.
3. **Speculative decoding.** For `nemotron-3.5-lightning-30b` the GGUF repo ships
   an MTP drafter that llama.cpp auto-detects:
   `__DRAFT_FILE__="mtp-NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf" __DRAFT_SIZE_GB__=1.16 ./ctr.sh push`
   Expect ~1.3–2× decode. Watch the acceptance rate in `bench`; below ~40% it is
   not paying for itself.
4. **Prefill ≠ decode.** A 20k-token agent prompt at 300 tok/s costs ~70 s before
   the first token. Raise `-ub` (512 → 1024/2048) if VRAM allows — that is a
   prefill-only knob — and keep system prompts/tool lists stable so
   `cache_prompt` can reuse the prefix.
5. **Do not chase parallel requests.** `-np 1` keeps the whole context for one
   stream; two concurrent requests on a T4 pair just split the same bandwidth.
6. **CUDA graphs** are disabled globally in `lib/cells.py`
   (`GGML_CUDA_DISABLE_GRAPHS=1`) to avoid MoE multi-GPU hangs on Turing. If a
   single-GPU project is stable, unsetting it recovers ~5–15% decode.
7. **Flash attention off on sm_75** is deliberate (prefill deadlock on Turing),
   but costs a little on attention-heavy models; test with
   `__FLASH_ATTN__=on ./ctr.sh push`.
8. **Check the hardware itself**: `nvidia-smi --query-gpu=clocks.sm,clocks.max.sm,temperature.gpu,pcie.link.width.current --format=csv`
   inside the kernel. A thermally throttled T4 can halve its clock.
9. **The tunnel is not the bottleneck** for tok/s, but every SSE flush pays an
   RTT through Cloudflare; judge speed with `bench` (server timings), not by
   watching the agent stream.

## Context limits, overflow errors, and compaction

llama-server's `-c` is the **whole** window: prompt **plus** generated tokens. A
client that treats `-c` as prompt space and then asks for 8k more output gets a
hard failure:

```json
{"error":{"code":400,"type":"exceed_context_size_error",
          "message":"the request exceeds the available context size, try increasing it"}}
```

`bin/cluster … agent` now writes a budget-aware OpenCode config, so a 32k server
looks like this instead of 32k-of-prompt:

| Piece | Tokens | Where |
| --- | ---: | --- |
| fixed system prompt + skills + tool schemas | 4–8k | compaction cannot shrink this |
| conversation (older turns → summary) | ≤ 6k kept verbatim | `compaction.keep.tokens` |
| generation | 8k | `limit.output` |
| safety margin | 512 | reserved |
| **prompt budget** | **~24k** | `limit.context` |

Automatic compaction is enabled (`compaction.auto`), triggers with 15% free
(`compaction.buffer`) — i.e. when a session reaches **85% of that model's own
window**, and on small windows the summary is prepared in the background so
the session does not stall for a minute of prefill.

> **Check your global config.** A `~/.config/opencode/opencode.jsonc` containing
> the V1 pair `"compaction": {"auto": false, "prune": true}` disables summaries
> everywhere and is a common cause of "context window exceeded" errors, because
> V2 ignores `prune`. The generated project config now sets `compaction.auto`
> explicitly, so it overrides that; removing `prune` and setting `auto: true`
> globally is still the cleaner fix.

Tune it without editing the script:

```bash
CLUSTER_MAX_OUTPUT=4096   ./bin/cluster <project> agent   # smaller replies, more history
CLUSTER_COMPACT_KEEP=8000 ./bin/cluster <project> agent   # keep more recent turns verbatim
CLUSTER_COMPACT_BUFFER=10% ./bin/cluster <project> agent  # wait until 90% full (default 15% = 85%)
CLUSTER_BG_COMPACTION=0   ./bin/cluster <project> agent   # disable experimental background summaries
CLUSTER_COMPACT_MODEL=openai/gpt-5-mini ./bin/cluster <project> agent  # summarize with another provider
```

Server-side, the cheapest fix is a bigger window where the architecture allows
it (`__CTX__=65536 ./ctr.sh push` — nearly free on the hybrid Lightning model,
expensive on dense 32B). As a last-resort safety net (it silently drops the
oldest turns instead of erroring):

```bash
__EXTRA_ARGS__="-b 512 -ub 512 --context-shift --keep 1024" ./ctr.sh push
```

### Open-source projects for context compression

Grouped by what they actually do — mixing these up is the usual mistake:

| Project | Approach | License | Fit for this setup |
| --- | --- | --- | --- |
| [OpenCode compaction](https://opencode.ai/docs/compaction/) | Summarize old turns, keep recent verbatim | MIT | ✅ already built in, now tuned by `bin/cluster` |
| [OpenHands SDK condensers](https://github.com/All-Hands-AI/agent-sdk/tree/main/openhands-sdk/openhands/sdk/context/condenser) | Pluggable condensers: LLM summarizing, token/size, pipeline | MIT | ⭐ best reference implementation to copy |
| [SWE-agent history processors](https://github.com/SWE-agent/SWE-agent/blob/main/sweagent/agent/history_processors.py) | `last_n`, `summarizer`, `tagged` history rewriting | MIT | ⭐ small, readable, battle-tested on code agents |
| [Cline auto-compact](https://github.com/cline/cline/blob/main/docs/features/auto-compact.mdx) | Agent-level compaction + hooks | Apache-2.0 | ⭐ good UX model (status, manual `/compact`) |
| [Roo Code condensing](https://github.com/RooCodeInc/Roo-Code/tree/main/src/core/condense) | Intelligent context condensing | Apache-2.0 | good for IDE-agent patterns |
| [Letta (MemGPT)](https://github.com/letta-ai/letta) | Memory hierarchy, self-editing memory blocks | Apache-2.0 | only if you want a memory-first agent, not a patch |
| [Mem0](https://github.com/mem0ai/mem0) | Long-term memory extraction + retrieval | Apache-2.0 | cross-session recall, not window compression |
| [Graphiti / Zep](https://github.com/getzep/graphiti) | Temporal knowledge graph memory | Apache-2.0 | cross-session recall with relationships |
| [Cognee](https://github.com/topoteretes/cognee) | Memory graph + ingestion pipelines | Apache-2.0 | same category as Mem0/Graphiti |
| [LLMLingua / LLMLingua-2](https://github.com/microsoft/LLMLingua) | Token-level prompt compression (2–20×) | MIT | ⚠️ fine for tool output/docs, risky for code diffs |
| [Selective Context](https://github.com/liyucheng09/Selective_Context) | Self-information based pruning | research code | experimental, same caveat as LLMLingua |
| [RAPTOR](https://github.com/parthsarthi03/raptor) | Recursive summary tree over documents | MIT | good for large doc/PDF corpora, not chat history |
| [LangMem](https://github.com/langchain-ai/langmem) | Memory tools for LangGraph agents | MIT | if you already use LangGraph |

**Recommended combination for a 32k coding agent on Kaggle**

1. OpenCode compaction (already on) with the tuned `keep`/`buffer` above.
2. Keep tool output short at the source — the proxy/agent should truncate
   `cat`/`grep`/test logs to the relevant window; OpenHands' *observation
   masking* condenser and SWE-agent's `last_n` processor are the patterns to copy.
3. Prefer retrieval over retention: let the agent re-read files it needs instead
   of keeping whole files in history.
4. Only add Mem0/Graphiti if you need memory across *sessions*; they do not solve
   a single long session hitting the window.
5. Avoid LLMLingua on code; it drops identifiers and silently changes semantics.

### ⚠️ Experimental — Edge0 latent MoE (not runnable on T4 yet)

| Project | Model | Runtime | Pack | Expect |
| --- | --- | --- | --- | --- |
| [`edge0-120b/`](edge0-120b/) | Edge0-120B, 120B / 6.1B active | Strata (source build, CUDA) | 92 GB q3k | 5–15 tok/s* |
| [`edge0-145b/`](edge0-145b/) | Edge0-145B, 145B / 6.6B active | Strata (source build, CUDA) | 105 GB q3k | 5–15 tok/s* |

\* Estimate. No prebuilt Linux engine, NVFP4 needs Blackwell (T4 is sm_75, so the
q3k pack), and the engine builds from source. `ctr.sh push` runs a preflight only.
Upstream decode: RTX 5090D NVFP4 124.9 tok/s, RTX 4090 Q3_K 95.0 tok/s.

## Requirements

- Python 3.9+ (clients are **stdlib-only** — no `pip install`).
- The `kaggle` CLI, authenticated with your own API token (`.env`).
- `opencode` on your `PATH` — only for `cluster … agent`.
- A remote-GPU account with internet access (e.g. free Kaggle GPU quota).

## Security

- **Never commit `.env`.** It is git-ignored; `.env.example` shows the format.
- Both tunnel URLs are **public** while the session runs — treat them as shared
  secrets and stop the session when you are done.
- The stop channel lives on its own tunnel behind a random per-run secret path,
  because Kaggle's public API token cannot cancel a session.
- Tokens generated at runtime (`url.txt`, `stop_url.txt`) are git-ignored.