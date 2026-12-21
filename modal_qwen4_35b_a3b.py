#!/usr/bin/env python3
"""
Modal deployment for Qwen4-35B-A3B (unsloth UD-IQ2_XXS) via llama.cpp b13045.

Features:
- Downloads 2-shard GGUF + mmproj from Hugging Face at build time (cached in volume)
- Installs llama.cpp b13045 with CUDA 12.8
- Starts llama-server with 256k context, q8_0 KV, flash attention
- Exposes OpenAI-compatible /v1/chat/completions endpoint
- Auto-scales to zero when idle (Modal serverless)

Prerequisites:
    pip install modal
    modal setup  # authenticate once
    modal volume create qwen4-35b-a3b-models  # create persistent volume once

Deploy:
    modal deploy modal_qwen4_35b_a3b.py

Test:
    curl -X POST https://<your-workspace>--qwen4-35b-a3b-serve.modal.run/v1/chat/completions \
      -H "Content-Type: application/json" \
      -d '{"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Hello!"}], "max_tokens": 100}'
"""

import modal
import os

# ─── Configuration ──────────────────────────────────────────────────────────
MODEL_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
MODEL_FILES = [
    "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
    "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf",
]
MMPROJ_FILE = "mmproj-F16.gguf"

# llama.cpp build
LLAMA_CPP_REPO = "ggml-org/llama.cpp"
LLAMA_BUILD = "b13045"  # tag with qwen4exp support

# Runtime params (match your kernel_config.py)
CTX = 262144
NGL = 99
SPLIT_MODE = "layer"
BATCH = 512
UBATCH = 512
FLASH_ATTN = "on"
CTK = "q8_0"
CTV = "q8_0"
PORT = 8080
SERVE_MINUTES = 660  # 11 hours max (Modal timeout is 3600s default, can increase)

# GPU: "L4" (24 GB, free tier fits), "A100-40GB", "A100-80GB", "H100"
GPU = "L4"

# ─── Modal App & Resources ─────────────────────────────────────────────────
app = modal.App("qwen4-35b-a3b")

# Persistent volume for model weights (survives deployments, shared across containers)
vol = modal.Volume.from_name("qwen4-35b-a3b-models", create_if_missing=True)
MODEL_DIR = "/models"

# Docker image with build-time model download + llama.cpp install
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "git", "wget", "curl", "ca-certificates",
        "build-essential", "cmake", "ninja-build",
        "libcurl4-openssl-dev",  # for llama.cpp HTTP
    )
    # Install CUDA 12.8 toolkit (for llama.cpp CUDA build)
    .run_commands(
        "wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb",
        "dpkg -i cuda-keyring_1.1-1_all.deb",
        "apt-get update && apt-get install -y cuda-toolkit-12-8",
    )
    .env({"PATH": "/usr/local/cuda-12.8/bin:$PATH", "LD_LIBRARY_PATH": "/usr/local/cuda-12.8/lib64:$LD_LIBRARY_PATH"})
    # Download model files at build time (cached in layer)
    .run_commands(
        f"mkdir -p {MODEL_DIR}",
        *[f"cd {MODEL_DIR} && wget -q --show-progress https://huggingface.co/{MODEL_REPO}/resolve/main/{f}" for f in MODEL_FILES],
        f"cd {MODEL_DIR} && wget -q --show-progress https://huggingface.co/{MODEL_REPO}/resolve/main/{MMPROJ_FILE}",
    )
    # Build llama.cpp b13045 with CUDA
    .run_commands(
        f"cd /tmp && git clone --depth 1 --branch {LLAMA_BUILD} https://github.com/{LLAMA_CPP_REPO}.git",
        f"cd /tmp/llama.cpp && cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=ON",
        f"cd /tmp/llama.cpp && cmake --build build --config Release -j$(nproc) --target llama-server",
        f"cp /tmp/llama.cpp/build/bin/llama-server /usr/local/bin/llama-server",
        f"chmod +x /usr/local/bin/llama-server",
    )
    # Verify llama-server works
    .run_commands("llama-server --version")
)

# ─── Model Download Function (runs at container startup, uses volume) ──────
def download_models():
    """Ensure model files exist in volume (idempotent)."""
    import subprocess
    for f in MODEL_FILES:
        dest = os.path.join(MODEL_DIR, f)
        if not os.path.exists(dest):
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            subprocess.run([
                "wget", "-q", "--show-progress",
                f"https://huggingface.co/{MODEL_REPO}/resolve/main/{f}",
                "-O", dest
            ], check=True)
    mmproj_dest = os.path.join(MODEL_DIR, MMPROJ_FILE)
    if not os.path.exists(mmproj_dest):
        subprocess.run([
            "wget", "-q", "--show-progress",
            f"https://huggingface.co/{MODEL_REPO}/resolve/main/{MMPROJ_FILE}",
            "-O", mmproj_dest
        ], check=True)

# ─── Server Function ───────────────────────────────────────────────────────
@app.function(
    image=image,
    gpu=GPU,
    volumes={MODEL_DIR: vol},
    timeout=SERVE_MINUTES * 60,  # convert to seconds
    scaledown_window=300,  # keep warm for 5 min after last request
    concurrency_limit=1,   # llama-server is single-process
    # Allow larger container for model weights
    memory=32768,  # 32 GiB RAM
    cpu=8,
)
@modal.web_server(port=PORT, startup_timeout=300)
def serve():
    import subprocess, os, time, signal, sys

    # Ensure models are in volume (first cold start downloads)
    download_models()

    # Model paths
    model_path = os.path.join(MODEL_DIR, MODEL_FILES[0])
    mmproj_path = os.path.join(MODEL_DIR, MMPROJ_FILE)

    # llama-server command
    cmd = [
        "llama-server",
        "-m", model_path,
        "--mmproj", mmproj_path,
        "-c", str(CTX),
        "-ngl", str(NGL),
        "-sm", SPLIT_MODE,
        "-b", str(BATCH),
        "-ub", str(UBATCH),
        "-fa", FLASH_ATTN,
        "-ctk", CTK,
        "-ctv", CTV,
        "--port", str(PORT),
        "--host", "0.0.0.0",
        "--no-mmap",  # Modal volumes are fast network storage
        "--mlock",    # try to lock memory
    ]

    print(f"Starting llama-server: {' '.join(cmd)}", flush=True)

    # Start server
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    # Stream logs
    for line in proc.stdout:
        print(line, end="", flush=True)

    # Wait for process
    proc.wait()

# ─── Optional: Separate model download job (run once to populate volume) ────
@app.function(
    image=image,
    volumes={MODEL_DIR: vol},
    timeout=1800,
)
def predownload_models():
    """Run once: modal run modal_qwen4_35b_a3b.py::predownload_models"""
    download_models()
    vol.commit()
    print("Models downloaded and committed to volume.")

# ─── Local entrypoint for testing ──────────────────────────────────────────
@app.local_entrypoint()
def main(action: str = "deploy"):
    """
    Usage:
        modal run modal_qwen4_35b_a3b.py                    # deploy (default)
        modal run modal_qwen4_35b_a3b.py::predownload_models  # pre-download models
    """
    if action == "predownload":
        predownload_models.remote()
    else:
        print("Deploy with: modal deploy modal_qwen4_35b_a3b.py")