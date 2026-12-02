# Unlimited-SVG (baidu/Unlimited-SVG)

**Image → SVG** multimodal model. Converts any image to structured, editable SVG code.

- **Architecture**: DeepSeek-OCR based, MoE (3B total, 0.5B active params)
- **Runtime**: vLLM (BF16, `--dtype bfloat16`)
- **Context**: 32K tokens (needed for long SVG output)
- **VRAM**: ~16 GB minimum (fits on 2×T4 with offloading)
- **Input**: 2048×2048 image (padded, aspect-preserving)
- **Output**: SVG code (up to ~30K tokens)

## Quick Start

```bash
./bin/cluster unlimited-svg up     # start kernel + tunnel
./bin/cluster unlimited-svg agent  # opens opencode (not a chat model)
```

The server exposes an OpenAI-compatible `/v1/chat/completions` endpoint that accepts images and returns SVG text.

## API Usage

```bash
# Health check
curl https://ai.883742.xyz/health

# Image to SVG (streaming recommended)
curl -X POST https://ai.883742.xyz/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "unlimited-svg",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}},
        {"type": "text", "text": "<image> SVG:"}
      ]
    }],
    "max_tokens": 30000,
    "temperature": 0,
    "stream": true
  }'
```

## Notes

- Not a chat model — purpose-built for image→SVG conversion
- Temperature: 0 for CAD/diagrams (exact geometry), 0.5–0.8 for photos
- Requires `trust-remote-code=True` (custom DeepSeek-OCR architecture)
- First run downloads ~6 GB model weights from Hugging Face
