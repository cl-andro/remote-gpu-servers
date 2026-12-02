# SANA-WM (bidirectional) — camera-controlled world model

© 2026 CL-Andro / Mohammad Zaid — All Rights Reserved.

[← back to Remote GPU Servers](../README.md)

Serves **`Efficient-Large-Model/SANA-WM_bidirectional`** — the camera-controlled
**image-to-video world model** — on Kaggle. Given a first frame, a text prompt,
and a camera trajectory (a WASD/IJKL key sequence or an `(F,4,4)` camera-to-world
`.npy`), it rolls out a **704 × 1280** clip with **6-DoF camera control**.

This is a video generator, not a chat model: `bin/cluster … agent` is refused and
the flow is `bin/cluster … video "prompt" --image first.png …`.

## What this project is (and is not)

| | This project (Kaggle) | Upstream Space (`multimodalart/sana-wm`) |
| --- | --- | --- |
| Refiner (LTX-2 sink-bidirectional, 37.76 GB transformer + 46 GB gemma) | ❌ skipped | ❌ `refiner=None` |
| Stage-1 DiT `sana_wm_1600m_720p` (10.65 GB) | ✅ | ✅ |
| LTX-2 VAE (`vae/`, 2.44 GB) | ✅ | ✅ |
| Text encoder `google/gemma-2-2b-it` | ✅ (on demand) | ✅ (on demand) |
| Intrinsics | Pi3X-estimated | Pi3X-estimated |
| Hardware | **2 × T4 (32 GB)** | single A10G (24 GB) |
| Output | 704 × 1280 mp4 (Sana-VAE decode) | 704 × 1280 mp4 |

The full tree is **103 GB**; the refiner sub-tree alone is ~84 GB. That cannot
fit a 2 × T4 session, so the notebook downloads **only** the Stage-1 artefacts
(DiT + VAE + config, ~13 GB) and decodes with the Sana VAE (`refiner=None`),
exactly like the Space.

## Why a clone at a pinned commit

The weights are **data-only** — the inference code lives in the
[`NVlabs/Sana`](https://github.com/NVlabs/Sana) repo (the Space vendors its
`feat/sana-wm` branch as `./Sana`). The cells clone Sana pinned to
**`40151c81`** (the "Add SANA-WM initial release" commit, PR #379) and import
`SanaWMPipeline` from `inference_video_scripts/inference_sana_wm.py`.

## What the cells do

1. **Setup** — clone Sana at the pinned commit; install the deps the Space uses
   (`mmcv==1.7.2` with `--no-build-isolation`, flash-attn with a stub for its
   CUDA extension, `pi3` for intrinsic estimation, `imageio[pyav,ffmpeg]`,
   `transformers`, `diffusers`, `timm` …); download `config.yaml`, the DiT
   checkpoint and the `vae/` folder only.
2. **Serve** — build `SanaWMPipeline(config, model_path, device="cuda",
   refiner=None, offload_vae=True)`; when two GPUs are present the gemma text
   encoder is moved to device 1 so the 16 GB DiT card keeps headroom. A stdlib
   HTTP server exposes a **job-based video API** (`/health`, `/v1/models`,
   `POST /v1/videos/generations`, `GET /v1/videos/{id}`, `GET /video/{id}.mp4`,
   `GET /v1/videos/last`) plus a WASD/IJKL web UI. The standard two Cloudflare
   tunnels are published (`CONTROL_URL` / `STOP_URL`).
3. **Keepalive** — health-check loop; the control tunnel ends the session.

## Quick start

```bash
./ctr.sh up                              # push to Kaggle + wait for the tunnel
../bin/cluster sana-wm-bidirectional url  # show the Web UI / API URL

# simple dolly-in clip from a photo
../bin/cluster sana-wm-bidirectional video \
  "A first-person view slowly pushing forward into a misty forest" \
  --image my_photo.png --action w-40,jw-24,w-40 -o clip.mp4

# camera-driven trajectory from an (F,4,4) npy
../bin/cluster sana-wm-bidirectional video \
  "Tracking shot around a sculpture" \
  --image sculpture.png --camera cam.npy --num-frames 81 --steps 40 -o clip.mp4

../bin/cluster sana-wm-bidirectional stop   # release the GPU
```

Build + download is long (~30–50 min with the pip builds and ~13 GB of weights),
and each generation takes a few minutes on two T4s — the CLI polls
`/v1/videos/{id}` until the job completes.

## API

```
POST /v1/videos/generations
{
  "image_b64": "<base64 PNG>",
  "prompt": "gentle dolly-in",
  "action": "w-40,jw-24,w-40",      // or "camera_b64": <base64 (F,4,4) npy>
  "num_frames": 81,                 // snapped to 8k+1, min 9, max 161
  "fps": 16,
  "steps": 40,
  "cfg_scale": 5.0,
  "seed": 42,
  "intrinsics": [fx, fy, cx, cy]    // optional; Pi3X-estimated if omitted
}
-> 202 {"id": "...", "status": "queued"}

GET /v1/videos/{id}                 # -> {"status": queued|running|completed|failed, ...}
GET /video/{id}.mp4                 # the finished clip
GET /v1/videos/last                 # most recent completed job id
```

## Tuning

- `__SANA_DEFAULT_FRAMES__` (81) — clip length; **memory-bound** on T4, keep ≤ 81
  (5 s @ 16 fps). 161 fits but is slow.
- `__SANA_DEFAULT_STEPS__` (40) — DiT sampling steps (10–80).
- `__SANA_INTRINSICS__` (`pi3x`) — `pi3x` estimates the camera intrinsics from
  the image (needs `pi3`); `default` uses a pinhole fallback when pi3 is
  unavailable.
- `__SANA_DEVICE_SPLIT__` (`1`) — put gemma on GPU 2 for dual-T4 headroom.
- `__SANA_MIN_DISK_GB__` (32) — preflight on `/kaggle/temp`.

## Stopping

```bash
./ctr.sh stop
```