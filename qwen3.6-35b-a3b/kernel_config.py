"""Project config for Qwen3.6-35B-A3B (MoE vision-language) server.

The shared generator (../lib/make_kernel.py) reads `CFG` and writes
`notebook.ipynb`. Edit values here, then run:  ./ctr.sh push

Qwen3.6-35B-A3B: 35B total / 3B active MoE, native 256K context, vision-capable.
UD-Q3_K_M GGUF (Unsloth Dynamic) + mmproj fits on Kaggle dual T4 (~30GB VRAM).
"""

CFG = {
    "__PROJECT_NAME__": "Qwen3.6-35B-A3B",
    "__MODEL_TYPE__": "llm",

    # --- model (downloaded ON KAGGLE) ---
    "__MODEL_REPO__": "unsloth/Qwen3.6-35B-A3B-GGUF",
    "__MODEL_FILE__": "Qwen3.6-35B-A3B-UD-Q3_K_M.gguf",
    "__MODEL_SIZE_GB__": "16.6",
    "__MODEL_ALIAS__": "qwen3.6-35b-a3b",

    # --- llama.cpp ---
    "__LLAMA_BUILD__": "b12676",
    "__LLAMA_CPP_REPO__": "ggml-org/llama.cpp",

    # --- runtime ---
    # Hybrid MoE (full-attention layers every 4th + gated-delta-net SSM layers),
    # so flash-attention is left off just like the other hybrid project.
    "__CTX__": "131072",
    "__NGL__": "99",
    "__SPLIT_MODE__": "layer",
    "__EXTRA_ARGS__": "-b 512 -ub 512",
    "__FLASH_ATTN__": "off",

    # --- networking ---
    "__PORT__": "8080",
    "__CTL_PORT__": "8081",
    "__SERVE_MINUTES__": "660",

    # --- vision projector ---
    "__MMPROJ_REPO__": "unsloth/Qwen3.6-35B-A3B-GGUF",
    "__MMPROJ_FILE__": "mmproj-BF16.gguf",
    "__MMPROJ_SIZE_GB__": "0.9",
    "__DRAFT_FILE__": "",
    "__DRAFT_SIZE_GB__": "",
    "__PLE_REPO__": "",
    "__PLE_FILE__": "",
    "__PLE_SIZE_GB__": "",
}
