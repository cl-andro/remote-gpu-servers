#!/usr/bin/env python3
"""Generic Kaggle kernel generator for the remote-GPU inference projects.

Usage
-----
    python3 lib/make_kernel.py <project-dir>

``<project-dir>`` must contain a ``kernel_config.py`` defining a ``CFG`` dict
whose keys are the ``__PLACEHOLDER__`` tokens documented in ``lib/cells.py``.
The generator writes ``<project-dir>/notebook.ipynb``.

Everything heavy (model download, llama.cpp, inference) happens ON KAGGLE.
Nothing is downloaded to the local machine.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from cells import CELLS, FLUX_CELLS, FLUX_FACE_CELLS, SDXL_CELLS, OMNIGEN_CELLS, JANUS_CELLS, Z_IMAGE_CELLS, PARSE_CELLS, MING_CELLS, SENSENOVA_CELLS, UNLIMITED_OCR_CELLS, XIAOMI_OCR_CELLS, SD_CHECKPOINT_CELLS, IDEOGRAM_CELLS, CELL_1_ENV, CELL_2_MODEL, CELL_5_KEEPALIVE  # noqa: E402
from edge0_cells import CELL_EDGE0_BUILD, CELL_EDGE0_SERVE  # noqa: E402
from diffusion_cells import CELL_DIFFUSION_BUILD, CELL_DIFFUSION_SERVE  # noqa: E402
from ink2_cells import CELL_INK2_SETUP, CELL_INK2_SERVE, CELL_INK2_KEEPALIVE  # noqa: E402
from vllm_cells import CELL_VLLM_SETUP, CELL_VLLM_SERVE, CELL_VLLM_KEEPALIVE  # noqa: E402
from sana_wm_cells import CELL_SANA_SETUP, CELL_SANA_SERVE, CELL_SANA_KEEPALIVE  # noqa: E402
from docling_cells import CELL_DOCLING_SETUP, CELL_DOCLING_SERVE, CELL_DOCLING_KEEPALIVE  # noqa: E402
from decision_cells import CELL_DECISION_SETUP, CELL_DECISION_SERVE, CELL_DECISION_KEEPALIVE  # noqa: E402

# Placeholders whose value is not allowed to be empty.
REQUIRED_LLM = (
    "__PROJECT_NAME__", "__MODEL_REPO__", "__MODEL_FILE__", "__MODEL_SIZE_GB__",
    "__LLAMA_BUILD__", "__CTX__", "__NGL__", "__PORT__", "__CTL_PORT__",
    "__SERVE_MINUTES__", "__MODEL_ALIAS__",
)

DEFAULTS_LLM = {
    "__EXTRA_MODEL_FILES__": "",
    "__MMPROJ_REPO__": "",
    "__MMPROJ_FILE__": "", "__MMPROJ_SIZE_GB__": "",
    "__DRAFT_FILE__": "", "__DRAFT_SIZE_GB__": "",
    "__PLE_REPO__": "", "__PLE_FILE__": "", "__PLE_SIZE_GB__": "",
    "__ADAPTER_REPO__": "", "__ADAPTER_FILE__": "", "__ADAPTER_SIZE_GB__": "",
    "__SPLIT_MODE__": "layer", "__EXTRA_ARGS__": "",
    "__FLASH_ATTN__": "off",
    "__LLAMA_CPP_REPO__": "ggml-org/llama.cpp",
    "__LLAMA_COMMIT__": "",
}

REQUIRED_FLUX = (
    "__PROJECT_NAME__", "__MODEL_REPO__", "__MODEL_FILE__", "__MODEL_SIZE_GB__",
    "__BASE_REPO__", "__PORT__", "__CTL_PORT__",
    "__SERVE_MINUTES__", "__MODEL_ALIAS__",
)

DEFAULTS_FLUX = {
    "__DEFAULT_STEPS__": "4",
    "__DEFAULT_WIDTH__": "1024",
    "__DEFAULT_HEIGHT__": "1024",
}

REQUIRED_FLUX_FACE = REQUIRED_FLUX
DEFAULTS_FLUX_FACE = {
    "__DEFAULT_STEPS__": "4",
    "__DEFAULT_WIDTH__": "1024",
    "__DEFAULT_HEIGHT__": "576",
}

REQUIRED_SDXL = (
    "__PROJECT_NAME__", "__MODEL_REPO__", "__PORT__", "__CTL_PORT__",
    "__SERVE_MINUTES__", "__MODEL_ALIAS__",
)

DEFAULTS_SDXL = {
    "__DEFAULT_STEPS__": "1",
    "__DEFAULT_WIDTH__": "512",
    "__DEFAULT_HEIGHT__": "512",
    "__MODEL_FILE__": "sdxl-turbo",
    "__MODEL_SIZE_GB__": "6.0",
}

REQUIRED_OMNIGEN = (
    "__PROJECT_NAME__", "__MODEL_REPO__", "__PORT__", "__CTL_PORT__",
    "__SERVE_MINUTES__", "__MODEL_ALIAS__",
)

DEFAULTS_OMNIGEN = {
    "__DEFAULT_STEPS__": "30",
    "__DEFAULT_WIDTH__": "1024",
    "__DEFAULT_HEIGHT__": "1024",
}

REQUIRED_JANUS = (
    "__PROJECT_NAME__", "__MODEL_REPO__", "__PORT__", "__CTL_PORT__",
    "__SERVE_MINUTES__", "__MODEL_ALIAS__",
)

DEFAULTS_JANUS = {
    "__DEFAULT_CFG__": "5.0",
    "__DEFAULT_TEMP__": "1.0",
}

REQUIRED_ZIMAGE = (
    "__PROJECT_NAME__", "__MODEL_REPO__", "__PORT__", "__CTL_PORT__",
    "__SERVE_MINUTES__", "__MODEL_ALIAS__",
)

DEFAULTS_ZIMAGE = {
    "__DEFAULT_STEPS__": "9",
    "__DEFAULT_WIDTH__": "1024",
    "__DEFAULT_HEIGHT__": "1024",
}

REQUIRED_IDEOGRAM = (
    "__PROJECT_NAME__", "__MODEL_REPO__", "__PORT__", "__CTL_PORT__",
    "__SERVE_MINUTES__", "__MODEL_ALIAS__",
)

DEFAULTS_IDEOGRAM = {
    "__DEFAULT_STEPS__": "28",
    "__DEFAULT_WIDTH__": "1024",
    "__DEFAULT_HEIGHT__": "1024",
}

REQUIRED_PARSE = (
    "__PROJECT_NAME__", "__MODEL_REPO__", "__PORT__", "__CTL_PORT__",
    "__SERVE_MINUTES__", "__MODEL_ALIAS__",
)

DEFAULTS_PARSE = {
    "__DEFAULT_MAX_TOKENS__": "4096",
}

REQUIRED_MING = (
    "__PROJECT_NAME__", "__MODEL_REPO__", "__PORT__", "__CTL_PORT__",
    "__SERVE_MINUTES__", "__MODEL_ALIAS__",
)

DEFAULTS_MING = {
    "__DEFAULT_LANGUAGE__": "English",
}

REQUIRED_SENSENOVA = (
    "__PROJECT_NAME__", "__MODEL_REPO__", "__PORT__", "__CTL_PORT__",
    "__SERVE_MINUTES__", "__MODEL_ALIAS__",
)

DEFAULTS_SENSENOVA = {
    "__CTX__": "32768",
    "__DEFAULT_MAX_TOKENS__": "4096",
}

REQUIRED_UNLIMITED_OCR = (
    "__PROJECT_NAME__", "__MODEL_REPO__", "__PORT__", "__CTL_PORT__",
    "__SERVE_MINUTES__", "__MODEL_ALIAS__",
)

DEFAULTS_UNLIMITED_OCR = {
    "__DEFAULT_MAX_TOKENS__": "4096",
}

REQUIRED_XIAOMI_OCR = (
    "__PROJECT_NAME__", "__MODEL_REPO__", "__PORT__", "__CTL_PORT__",
    "__SERVE_MINUTES__", "__MODEL_ALIAS__",
)

DEFAULTS_XIAOMI_OCR = {
    "__DEFAULT_MAX_TOKENS__": "4096",
}

REQUIRED_SD_CHECKPOINT = (
    "__PROJECT_NAME__", "__MODEL_REPO__", "__MODEL_FILE__", "__MODEL_SIZE_GB__",
    "__PORT__", "__CTL_PORT__",
    "__SERVE_MINUTES__", "__MODEL_ALIAS__",
)

DEFAULTS_SD_CHECKPOINT = {
    "__DEFAULT_STEPS__": "20",
    "__DEFAULT_WIDTH__": "512",
    "__DEFAULT_HEIGHT__": "512",
    "__VAE_PATH__": "",
    "__LORA_PATH__": "",
    "__LORA_SCALE__": "1.0",
    "__MODEL_PATH__": "",
}

# Edge0 latent-MoE packs are not llama.cpp models: preflight only for now.
REQUIRED_EDGE0 = (
    "__PROJECT_NAME__", "__MODEL_REPO__", "__PORT__", "__CTL_PORT__",
    "__SERVE_MINUTES__", "__MODEL_ALIAS__", "__CTX__",
)

DEFAULTS_EDGE0 = {
    "__MODEL_FILE__": "model-skeleton.gguf",
    "__MODEL_SIZE_GB__": "5.99",
}

# Block-diffusion (DiffusionGemma) needs a llama.cpp fork that knows the
# "diffusion-gemma" architecture, so it gets its own build+serve cells instead
# of the standard llama-server path.
REQUIRED_DIFFUSION = (
    "__PROJECT_NAME__", "__MODEL_REPO__", "__MODEL_FILE__", "__MODEL_SIZE_GB__",
    "__CTX__", "__NGL__", "__PORT__", "__CTL_PORT__",
    "__SERVE_MINUTES__", "__MODEL_ALIAS__",
)

DEFAULTS_DIFFUSION = {
    "__EXTRA_MODEL_FILES__": "",
    "__SPLIT_MODE__": "layer",
    "__EXTRA_ARGS__": "",
    "__FLASH_ATTN__": "off",
    # optional companion downloads (none for the diffusion GGUF)
    "__MMPROJ_REPO__": "", "__MMPROJ_FILE__": "", "__MMPROJ_SIZE_GB__": "",
    "__DRAFT_FILE__": "", "__DRAFT_SIZE_GB__": "",
    "__PLE_REPO__": "", "__PLE_FILE__": "", "__PLE_SIZE_GB__": "",
    "__ADAPTER_REPO__": "", "__ADAPTER_FILE__": "", "__ADAPTER_SIZE_GB__": "",
    # Fork of llama.cpp carrying ggml-org/llama.cpp#24427 (diffusion-gemma).
    "__DIFF_REPO__": "lnigam/llama.cpp",
    "__DIFF_REF__": "nvidia-diffusion-gemma",
    "__DIFF_COMMIT__": "dd0cf04459b0c4f43aa6667dbc0879ac0cd50323",
    "__DIFF_TARGET__": "llama-diffusion-gemma-server",
    "__DIFF_STEPS__": "48",
    # Kaggle dual Tesla T4 -> compute capability 7.5
    "__CUDA_ARCHS__": "75",
}

# Scream-P100 ink2 engine (Inkling 2 Mini) - bespoke CUDA engine, not llama.cpp.
# It ships prebuilt for P100 (sm_60); these cells rebuild it for Kaggle's T4.
REQUIRED_INK2 = (
    "__PROJECT_NAME__", "__MODEL_ALIAS__", "__PORT__", "__CTL_PORT__",
    "__SERVE_MINUTES__", "__CTX__",
)

DEFAULTS_INK2 = {
    # pin the Scream-P100 commit we validated against (sm_75 T4 rebuild)
    "__INK2_REF__": "b9e9c66b4f986d2fa78f588a64829dd01865281d",
    "__INK2_ARCH__": "75",
    "__INK2_DRAFTER__": "dspark",     # dspark (validated) | dflash2 | none
    "__INK2_PICTURES__": "0",         # 1 -> also build ink2_vis + download mmproj (extra build time)
    # engine-native model layout (NVFP4 + Q8_0, what ink2's GGUF reader accepts)
    "__MODEL_REPO__": "Xylolabs/Inkling-2-Mini-GGUF",
    "__MODEL_FILE__": "Inkling-2-Mini-NVFP4-Lite.gguf",
    "__MODEL_SIZE_GB__": "17.6",
    "__DRAFT_FILE__": "dspark-Inkling-2-Mini-Q8_0.gguf",
    "__DRAFT_SIZE_GB__": "0.40",     # the _Old drafter setup.sh uses is 0.402 GB
    "__MMPROJ_REPO__": "Xylolabs/Inkling-2-Mini-GGUF",
    "__MMPROJ_FILE__": "mmproj-Inkling-2-Mini-BF16.gguf",
    "__MMPROJ_SIZE_GB__": "0.64",
    "__EXTRA_ARGS__": "",
    "__SPLIT_MODE__": "layer",
    "__FLASH_ATTN__": "off",
    "__ADAPTER_REPO__": "", "__ADAPTER_FILE__": "", "__ADAPTER_SIZE_GB__": "",
    "__PLE_REPO__": "", "__PLE_FILE__": "", "__PLE_SIZE_GB__": "",
}

# vLLM + the looped-qwen plugin (Looped-Qwen3.8-27B). NOT a GGUF / NOT llama.cpp.
# Documented limitation: base model needs 48 GB+ VRAM; won't run on Kaggle T4.
REQUIRED_VLLM = (
    "__PROJECT_NAME__", "__MODEL_REPO__", "__MODEL_ALIAS__", "__PORT__",
    "__CTL_PORT__", "__SERVE_MINUTES__",
)

DEFAULTS_VLLM = {
    "__MODEL_FILE__": "", "__MODEL_SIZE_GB__": "",
    "__MAX_MODEL_LEN__": "81920",
    "__MIN_VRAM_GB__": "48",
    "__HF_TOKEN__": "",
    "__VLLM_EXTRA_ARGS__": "",
    "__EXTRA_ARGS__": "",
    "__CTX__": "81920",
    "__MMPROJ_REPO__": "", "__MMPROJ_FILE__": "", "__MMPROJ_SIZE_GB__": "",
    "__DRAFT_FILE__": "", "__DRAFT_SIZE_GB__": "",
    "__ADAPTER_REPO__": "", "__ADAPTER_FILE__": "", "__ADAPTER_SIZE_GB__": "",
    "__PLE_REPO__": "", "__PLE_FILE__": "", "__PLE_SIZE_GB__": "",
}

# Granite-Docling-V2: a 2.68B vision-language OCR/document model served by
# vLLM's nightly wheel with the Hugging Face ``transformers`` model impl.
REQUIRED_DOCLING = (
    "__PROJECT_NAME__", "__MODEL_REPO__", "__MODEL_ALIAS__", "__PORT__",
    "__CTL_PORT__", "__SERVE_MINUTES__",
)

DEFAULTS_DOCLING = {
    "__MAX_MODEL_LEN__": "32768",
    "__DOCLING_MAX_TOKENS__": "16384",
    "__DOCLING_DTYPE__": "float16",   # Turing (T4) has no native bf16
    "__DOCLING_MTP__": "1",           # output-identical MTP drafter; falls back
    "__DOCLING_GPU__": "0",           # 5.4 GB of weights -> one T4 is enough
    "__HF_TOKEN__": "",
    "__VLLM_EXTRA_ARGS__": "",
    "__EXTRA_ARGS__": "",
    "__CTX__": "32768",
    "__MODEL_FILE__": "", "__MODEL_SIZE_GB__": "",
    "__MMPROJ_REPO__": "", "__MMPROJ_FILE__": "", "__MMPROJ_SIZE_GB__": "",
    "__DRAFT_FILE__": "", "__DRAFT_SIZE_GB__": "",
    "__ADAPTER_REPO__": "", "__ADAPTER_FILE__": "", "__ADAPTER_SIZE_GB__": "",
    "__PLE_REPO__": "", "__PLE_FILE__": "", "__PLE_SIZE_GB__": "",
}

# SenseNova-Decision-4B: a 4B multimodal *decision* model (structured JSON,
# NOT chat). Built from OpenSenseNova/SenseNova-Decision at a pinned commit and
# served by its own HTTP server + auth/stop proxy cells.
REQUIRED_DECISION = (
    "__PROJECT_NAME__", "__MODEL_REPO__", "__MODEL_FILE__", "__MODEL_SIZE_GB__",
    "__MODEL_ALIAS__", "__PORT__", "__CTL_PORT__", "__SERVE_MINUTES__",
)

DEFAULTS_DECISION = {
    "__DECISION_REPO__": "OpenSenseNova/SenseNova-Decision",
    "__DECISION_COMMIT__": "6320962c3725325120cf174a84d2b77f2eb7ddbe",
    "__CTX__": "262144",
    "__EXTRA_ARGS__": "",
    "__MMPROJ_FILE__": "", "__MMPROJ_SIZE_GB__": "",
    "__DRAFT_FILE__": "", "__DRAFT_SIZE_GB__": "",
    "__PLE_REPO__": "", "__PLE_FILE__": "", "__PLE_SIZE_GB__": "",
    "__ADAPTER_REPO__": "", "__ADAPTER_FILE__": "", "__ADAPTER_SIZE_GB__": "",
}

# SANA-WM: an image-to-video world model served from the NVlabs/Sana repo
# (pinned to the SANA-WM initial-release commit), NOT a llama.cpp GGUF model.
# Stage-1 is what fits on 2 x T4; the refiner/ (84 GB) is explicitly skipped.
REQUIRED_SANA = (
    "__PROJECT_NAME__", "__MODEL_ALIAS__", "__PORT__", "__CTL_PORT__",
    "__SERVE_MINUTES__",
)

DEFAULTS_SANA = {
    # Sana repo + the SANA-WM initial-release commit (PR #379, merged 2026-05-21)
    "__SANA_REPO__": "NVlabs/Sana",
    "__SANA_COMMIT__": "40151c81172a981f4ba24286cf9ef4b08912f653",
    "__SANA_SRC__": "/kaggle/temp/Sana",
    # HF repo that hosts the weights + the Stage-1 artefacts we fetch.
    "__HF_REPO__": "Efficient-Large-Model/SANA-WM_bidirectional",
    "__SANA_MODEL_DIR__": "/kaggle/temp/models/sana-wm",
    "__SANA_MODEL_FILE__": "sana_wm_1600m_720p.safetensors",
    "__SANA_MODEL_SIZE_GB__": "10.65",
    "__SANA_VAE_SIZE_GB__": "2.44",
    # intrinsics: pi3x (needs the pi3 package; best accuracy) | default (pinhole)
    "__SANA_INTRINSICS__": "pi3x",
    # 1 -> move the gemma text encoder to GPU 2 on a dual-T4 box
    "__SANA_DEVICE_SPLIT__": "1",
    "__SANA_DEFAULT_FRAMES__": "81",
    "__SANA_DEFAULT_FPS__": "16",
    "__SANA_DEFAULT_STEPS__": "40",
    "__SANA_MIN_DISK_GB__": "32",
    "__SANA_VIDEO_PREFIX__": "sana-wm",
    # companion placeholders kept empty (nothing extra to fetch)
    "__MODEL_REPO__": "", "__MODEL_FILE__": "", "__MODEL_SIZE_GB__": "",
    "__CTX__": "", "__NGL__": "",
    "__MMPROJ_REPO__": "", "__MMPROJ_FILE__": "", "__MMPROJ_SIZE_GB__": "",
    "__DRAFT_FILE__": "", "__DRAFT_SIZE_GB__": "",
    "__ADAPTER_REPO__": "", "__ADAPTER_FILE__": "", "__ADAPTER_SIZE_GB__": "",
    "__PLE_REPO__": "", "__PLE_FILE__": "", "__PLE_SIZE_GB__": "",
    "__EXTRA_ARGS__": "",
}


COMMON_DEFAULTS = {
    "__CLOUDFLARE_TUNNEL_TOKEN__": "",
    "__STATIC_URL__": "",
    "__AUTH_USER__": "",
    "__AUTH_PASS__": "",
    "__AUTH_KEY__": "",
}


def load_cfg(project_dir: str) -> dict:
    path = os.path.join(project_dir, "kernel_config.py")
    if not os.path.exists(path):
        raise SystemExit(f"missing {path}")
    env_file = os.path.join(os.path.dirname(HERE), ".env")
    if os.path.exists(env_file):
        with open(env_file) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip("'\"")
                if k not in os.environ and v:
                    os.environ[k] = v

    spec = importlib.util.spec_from_file_location("kernel_config", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = dict(getattr(mod, "CFG", {}))

    model_type = cfg.get("__MODEL_TYPE__", "llm")
    if model_type == "flux":
        defaults = dict(DEFAULTS_FLUX)
        required = REQUIRED_FLUX
    elif model_type in ("flux-face", "flux_face"):
        defaults = dict(DEFAULTS_FLUX_FACE)
        required = REQUIRED_FLUX_FACE
    elif model_type == "sdxl":
        defaults = dict(DEFAULTS_SDXL)
        required = REQUIRED_SDXL
    elif model_type == "omnigen":
        defaults = dict(DEFAULTS_OMNIGEN)
        required = REQUIRED_OMNIGEN
    elif model_type == "janus":
        defaults = dict(DEFAULTS_JANUS)
        required = REQUIRED_JANUS
    elif model_type == "zimage":
        defaults = dict(DEFAULTS_ZIMAGE)
        required = REQUIRED_ZIMAGE
    elif model_type == "ideogram":
        defaults = dict(DEFAULTS_IDEOGRAM)
        required = REQUIRED_IDEOGRAM
    elif model_type in ("parse", "nemotron-parse"):
        defaults = dict(DEFAULTS_PARSE)
        required = REQUIRED_PARSE
    elif model_type in ("ming-tts", "tts", "ming"):
        defaults = dict(DEFAULTS_MING)
        required = REQUIRED_MING
    elif model_type in ("sensenova", "sensenova-loop", "loop"):
        defaults = dict(DEFAULTS_SENSENOVA)
        required = REQUIRED_SENSENOVA
    elif model_type in ("unlimited-ocr", "unlimited-ocr-2", "uocr", "uocr-2"):
        defaults = dict(DEFAULTS_UNLIMITED_OCR)
        required = REQUIRED_UNLIMITED_OCR
    elif model_type in ("xiaomi-ocr", "xiaomi-ocr-0", "xiaomi"):
        defaults = dict(DEFAULTS_XIAOMI_OCR)
        required = REQUIRED_XIAOMI_OCR
    elif model_type == "sd-checkpoint":
        defaults = dict(DEFAULTS_SD_CHECKPOINT)
        required = REQUIRED_SD_CHECKPOINT
    elif model_type == "edge0":
        defaults = dict(DEFAULTS_EDGE0)
        required = REQUIRED_EDGE0
    elif model_type in ("diffusion", "diffusion-gemma", "block-diffusion"):
        defaults = dict(DEFAULTS_DIFFUSION)
        required = REQUIRED_DIFFUSION
    elif model_type in ("ink2", "scream-ink2", "scream", "inkling2-ink2"):
        defaults = dict(DEFAULTS_INK2)
        required = REQUIRED_INK2
    elif model_type in ("vllm", "vllm-plugin", "looped"):
        defaults = dict(DEFAULTS_VLLM)
        required = REQUIRED_VLLM
    elif model_type in ("sana-wm", "sana_wm", "video", "world-model",
                        "image-to-video"):
        defaults = dict(DEFAULTS_SANA)
        required = REQUIRED_SANA
    elif model_type in ("docling", "granite-docling"):
        defaults = dict(DEFAULTS_DOCLING)
        required = REQUIRED_DOCLING
    elif model_type in ("decision", "sensenova-decision"):
        defaults = dict(DEFAULTS_DECISION)
        required = REQUIRED_DECISION
    else:
        defaults = dict(DEFAULTS_LLM)
        required = REQUIRED_LLM

    defaults.update(COMMON_DEFAULTS)

    for key, val in defaults.items():
        cfg.setdefault(key, val)

    env_map = {
        "__CLOUDFLARE_TUNNEL_TOKEN__": os.environ.get("CLOUDFLARE_TUNNEL_TOKEN", ""),
        "__STATIC_URL__": os.environ.get("CLUSTER_URL", ""),
        "__AUTH_USER__": os.environ.get("CLUSTER_AUTH_USER", ""),
        "__AUTH_PASS__": os.environ.get("CLUSTER_AUTH_PASS", ""),
        "__AUTH_KEY__": os.environ.get("CLUSTER_API_KEY", ""),
    }
    for k, v in env_map.items():
        if v:
            cfg[k] = v

    # Allow overriding any config key via environment variable (e.g. __MODEL_FILE__=...)
    for key in set(required) | set(defaults):
        if key in os.environ:
            cfg[key] = os.environ[key]
    missing = [k for k in required if not cfg.get(k)]
    if missing:
        raise SystemExit(f"{path}: missing CFG keys: {', '.join(missing)}")
    return cfg


def render(src: str, cfg: dict) -> str:
    for key, val in cfg.items():
        src = src.replace(key, str(val))
    return src


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    project_dir = os.path.abspath(sys.argv[1])
    cfg = load_cfg(project_dir)

    model_type = cfg.get("__MODEL_TYPE__", "llm")
    if model_type == "flux":
        template_cells = FLUX_CELLS
    elif model_type in ("flux-face", "flux_face"):
        template_cells = FLUX_FACE_CELLS
    elif model_type == "sdxl":
        template_cells = SDXL_CELLS
    elif model_type == "omnigen":
        template_cells = OMNIGEN_CELLS
    elif model_type == "janus":
        template_cells = JANUS_CELLS
    elif model_type == "zimage":
        template_cells = Z_IMAGE_CELLS
    elif model_type == "ideogram":
        template_cells = IDEOGRAM_CELLS
    elif model_type in ("parse", "nemotron-parse"):
        template_cells = PARSE_CELLS
    elif model_type in ("ming-tts", "tts", "ming"):
        template_cells = MING_CELLS
    elif model_type in ("sensenova", "sensenova-loop", "loop"):
        template_cells = SENSENOVA_CELLS
    elif model_type in ("unlimited-ocr", "unlimited-ocr-2", "uocr", "uocr-2"):
        template_cells = UNLIMITED_OCR_CELLS
    elif model_type in ("xiaomi-ocr", "xiaomi-ocr-0", "xiaomi"):
        template_cells = XIAOMI_OCR_CELLS
    elif model_type == "sd-checkpoint":
        template_cells = SD_CHECKPOINT_CELLS
    elif model_type == "edge0":
        template_cells = [CELL_1_ENV, CELL_EDGE0_BUILD, CELL_EDGE0_SERVE, CELL_5_KEEPALIVE]
    elif model_type in ("diffusion", "diffusion-gemma", "block-diffusion"):
        template_cells = [CELL_1_ENV, CELL_2_MODEL, CELL_DIFFUSION_BUILD,
                          CELL_DIFFUSION_SERVE, CELL_5_KEEPALIVE]
    elif model_type in ("ink2", "scream-ink2", "scream", "inkling2-ink2"):
        template_cells = [CELL_1_ENV, CELL_INK2_SETUP, CELL_INK2_SERVE,
                          CELL_INK2_KEEPALIVE]
    elif model_type in ("vllm", "vllm-plugin", "looped"):
        template_cells = [CELL_1_ENV, CELL_VLLM_SETUP, CELL_VLLM_SERVE,
                          CELL_VLLM_KEEPALIVE]
    elif model_type in ("sana-wm", "sana_wm", "video", "world-model",
                        "image-to-video"):
        template_cells = [CELL_1_ENV, CELL_SANA_SETUP, CELL_SANA_SERVE,
                          CELL_SANA_KEEPALIVE]
    elif model_type in ("docling", "granite-docling"):
        template_cells = [CELL_1_ENV, CELL_DOCLING_SETUP, CELL_DOCLING_SERVE,
                          CELL_DOCLING_KEEPALIVE]
    elif model_type in ("decision", "sensenova-decision"):
        template_cells = [CELL_1_ENV, CELL_DECISION_SETUP, CELL_DECISION_SERVE,
                          CELL_DECISION_KEEPALIVE]
    else:
        template_cells = CELLS
    cells = [render(c, cfg) for c in template_cells]

    # Fail fast if any placeholder is left unsubstituted.
    for i, c in enumerate(cells):
        if "__" in c:
            leftovers = sorted({t for t in c.split() if t.startswith("__") and t.endswith("__")})
            if leftovers:
                raise SystemExit(f"cell {i}: unsubstituted placeholders {leftovers}")
        compile(c, f"<cell{i}>", "exec")

    nb = {
        "cells": [
            {"cell_type": "code", "execution_count": None, "metadata": {},
             "outputs": [], "source": [(ln + "\n") for ln in c.strip("\n").split("\n")]}
            for c in cells
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    out = os.path.join(project_dir, "notebook.ipynb")
    with open(out, "w") as f:
        json.dump(nb, f, indent=1)
    print(f"wrote {out} ({len(cells)} cells) for {cfg['__PROJECT_NAME__']}")


if __name__ == "__main__":
    main()