#!/usr/bin/env python3
"""
Modal deployment for Qwen4-35B-A3B-Uncensored (AtomicChat AD-IQ2_XXS) via llama.cpp b13045.

Single-file GGUF (23.14 GB) — no multi-shard logic needed.

Deploy:
    modal deploy modal_qwen4_35b_a3b_uncensored.py

Prerequisites (once):
    pip install modal
    modal setup
    modal volume create qwen4-35b-a3b-uncensored-models
"""

import modal
import os

# ─── Configuration ──────────────────────────────────────────────────────────
MODEL_REPO = "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF"
MODEL_FILE = "Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS.gguf"  # 23.14 GB single file
MMPROJ_FILE = "mmproj-Qwen4-35B-A3B-F16.gguf"             # 0.86 GB

LLAMA_CPP_REPO = "ggml-org/llama.cpp"
LLAMA_BUILD = "b13045"

CTX = 262144
NGL = 99
SPLIT_MODE = "layer"
BATCH = 512
UBATCH = 512
FLASH_ATTN = "on"
CTK = "q8_0"
CTV = "q8_0"
PORT = 8080
SERVE_MINUTES = 660
GPU = "L4"  # or "A100-40GB" for more headroom

# ─── Modal App & Resources ─────────────────────────────────────────────────
app = modal.App("qwen4-35b-a3b-uncensored")
vol = modal.Volume.from_name("qwen4-35b-a3b-uncensored-models", create_if_missing=True)
MODEL_DIR = "/models"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "git", "wget", "curl", "ca-certificates",
        "build-essential", "cmake", "ninja-build",
        "libcurl4-openssl-dev",
    )
    .run_commands(
        "wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb",
        "dpkg -i cuda-keyring_1.1-1_all.deb",
        "apt-get update && apt-get install -y cuda-toolkit-12-8",
    )
    .env({"PATH": "/usr/local/cuda-12.8/bin:$PATH", "LD_LIBRARY_PATH": "/usr/local/cuda-12.8/lib64:$LD_LIBRARY_PATH"})
    # Download single-file model at build time
    .run_commands(
        f"mkdir -p {MODEL_DIR}",
        f"cd {MODEL_DIR} && wget -q --show-progress https://huggingface.co/{MODEL_REPO}/resolve/main/{MODEL_FILE}",
        f"cd {MODEL_DIR} && wget -q --show-progress https://huggingface.co/{MODEL_REPO}/resolve/main/{MMPROJ_FILE}",
    )
    # Build llama.cpp b13045
    .run_commands(
        f"cd /tmp && git clone --depth 1 --branch {LLAMA_BUILD} https://github.com/{LLAMA_CPP_REPO}.git",
        f"cd /tmp/llama.cpp && cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=ON",
        f"cd /tmp/llama.cpp && cmake --build build --config Release -j$(nproc) --target llama-server",
        f"cp /tmp/llama.cpp/build/bin/llama-server /usr/local/bin/llama-server",
        f"chmod +x /usr/local/bin/llama-server",
    )
    .run_commands("llama-server --version")
)

def download_models():
    import subprocess
    model_dest = os.path.join(MODEL_DIR, MODEL_FILE)
    if not os.path.exists(model_dest):
        subprocess.run([
            "wget", "-q", "--show-progress",
            f"https://huggingface.co/{MODEL_REPO}/resolve/main/{MODEL_FILE}",
            "-O", model_dest
        ], check=True)
    mmproj_dest = os.path.join(MODEL_DIR, MMPROJ_FILE)
    if not os.path.exists(mmproj_dest):
        subprocess.run([
            "wget", "-q", "--show-progress",
            f"https://huggingface.co/{MODEL_REPO}/resolve/main/{MMPROJ_FILE}",
            "-O", mmproj_dest
        ], check=True)

@app.function(
    image=image,
    gpu=GPU,
    volumes={MODEL_DIR: vol},
    timeout=SERVE_MINUTES * 60,
    scaledown_window=300,
    concurrency_limit=1,
    memory=32768,
    cpu=8,
)
@modal.web_server(port=PORT, startup_timeout=300)
def serve():
    import subprocess, os

    download_models()

    model_path = os.path.join(MODEL_DIR, MODEL_FILE)
    mmproj_path = os.path.join(MODEL_DIR, MMPROJ_FILE)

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
        "--no-mmap",
        "--mlock",
    ]

    print(f"Starting llama-server: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end="", flush=True)
    proc.wait()

@app.function(
    image=image,
    volumes={MODEL_DIR: vol},
    timeout=1800,
)
def predownload_models():
    """Run once: modal run modal_qwen4_35b_a3b_uncensored.py::predownload_models"""
    download_models()
    vol.commit()
    print("Models downloaded and committed to volume.")

@app.local_entrypoint()
def main(action: str = "deploy"):
    if action == "predownload":
        predownload_models.remote()
    else:
        print("Deploy with: modal deploy modal_qwen4_35b_a3b_uncensored.py")