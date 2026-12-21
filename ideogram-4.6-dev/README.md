# Ideogram 4.6 Dev — Remote GPU Image Generation Server

Run **Ideogram 4.6 Dev** (9B diffusion transformer) on **Kaggle T4×2** and drive it from your PC via HTTPS tunnels.

## 🎯 Model Overview

| Property | Value |
|----------|-------|
| **Model** | `ideogram-ai/Ideogram-4.6-dev-fp8` (fp8 quantized, 21 GB) |
| **Architecture** | 9B DiT (Diffusion Transformer) with Flow Matching |
| **Text Encoder** | Qwen3-VL-8B (multimodal, intermediate hidden states) |
| **VAE** | Flux 2 VAE (`flux2-vae`) |
| **Native Resolution** | Up to 4096×4096 (4K) |
| **Strengths** | Best-in-class text rendering, precise instruction following, image editing, graphic design |

## 🚀 Quick Start

```bash
# From the repo root
cd ideogram-4.6-dev
./ctr.sh up          # Push notebook, start kernel, wait for URL
./ctr.sh test        # Health check
./ctr.sh chat        # Interactive chat (requires opencode)
```

The `up` command prints a public `https://*.trycloudflare.com` URL. That URL hosts:

- **Web UI** — `https://<url>/` (browser-based image generation)
- **OpenAI-compatible API** — `https://<url>/v1/images/generations`
- **Health endpoint** — `https://<url>/health`

## 📡 API Usage

```bash
# Generate an image
curl -X POST "$URL/v1/images/generations" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "A movie poster for a sci-fi thriller titled NEON SHADOWS, cyberpunk detective in rain-soaked neon alley, cinematic lighting, hyper-detailed, 4k",
    "width": 1024,
    "height": 1024,
    "num_inference_steps": 28
  }'
```

**Response:**
```json
{
  "images": [{ "b64_json": "iVBORw0KGgoAAAANSUhEUg..." }]
}
```

## ⚙️ Configuration

Edit `kernel_config.py` to override defaults:

```python
CFG = {
    "__PROJECT_NAME__": "Ideogram 4.6 Dev",
    "__MODEL_TYPE__": "ideogram",
    "__MODEL_REPO__": "ideogram-ai/Ideogram-4.6-dev-fp8",  # or bf16 version
    "__MODEL_ALIAS__": "ideogram-4.6-dev",
    "__PORT__": "8080",
    "__CTL_PORT__": "8081",
    "__SERVE_MINUTES__": "660",        # 11h session (Kaggle max ~12h)
    "__DEFAULT_STEPS__": "28",         # 28 (recommended) / 48 (max quality)
    "__DEFAULT_WIDTH__": "1024",
    "__DEFAULT_HEIGHT__": "1024",
}
```

**Environment overrides** (no file edits needed):
```bash
__MODEL_REPO__="ideogram-ai/Ideogram-4.6-dev" ./ctr.sh push   # Use bf16 (38 GB, needs CPU offload)
__DEFAULT_STEPS__=48 ./ctr.sh push                             # Higher quality
__SERVE_MINUTES__=720 ./ctr.sh push                            # Longer session
```

## 🎨 Generation Parameters

| Parameter | Default | Range | Notes |
|-----------|---------|-------|-------|
| `width` / `height` | 1024 | 64–4096 (multiples of 64) | Native 4K support |
| `num_inference_steps` | 28 | 16–48 | 28 recommended, 48 max quality |
| `seed` | random | any integer | For reproducibility |

## 💾 VRAM Considerations

- **fp8 (21 GB)** — Fits on 2×T4 (32 GB) with `enable_model_cpu_offload()`
- **bf16 (38 GB)** — Requires aggressive CPU offloading, slower

The notebook auto-detects VRAM and enables CPU offload if < 20 GB free.

## 🛠️ Commands

| Command | Description |
|---------|-------------|
| `./ctr.sh push` | Regenerate notebook + push to Kaggle |
| `./ctr.sh up` | Push + wait for tunnel URL |
| `./ctr.sh url` | Fetch tunnel URL from logs |
| `./ctr.sh status` | Check kernel status |
| `./ctr.sh logs` | Show recent logs |
| `./ctr.sh follow` | Live-tail logs |
| `./ctr.sh test` | Health check + sample generation |
| `./ctr.sh bench` | Timed generation benchmark |
| `./ctr.sh chat` | Open opencode agent session |
| `./ctr.sh stop` | Stop kernel, free GPU |
| `./ctr.sh stop-url` | Show stop URL |
| `./ctr.sh output` | Download run outputs |

## 🔧 Requirements

- Python 3.9+
- `kaggle` CLI authenticated (`kaggle kernels push` works)
- `opencode` on PATH (for `chat` command)
- Kaggle account with GPU quota

## 📝 License

- **Model**: Ideogram 4.6 Dev — permissive license (full weights, commercial use allowed)
- **Code**: This repo — proprietary (CL-Andro / Mohammad Zaid)

## 🙏 Credits

- [Ideogram](https://ideogram.ai/) for the open-weight model
- [Hugging Face Diffusers](https://github.com/huggingface/diffusers) for `Ideogram46Pipeline`
- This project's shared infrastructure under `lib/` and `bin/`