"""Project config for Loyal Puli 1.5 30B (ternary Muse Glimmer 1.5 30B) server.

The shared generator (../lib/make_kernel.py) reads `CFG` and writes
`notebook.ipynb`. Edit values here, then run:  ./ctr.sh push

Loyal Puli 1.5 is Loyal AI's ternary build of Meta's Muse Glimmer 1.5 30B
(27.85B params, 131K context, thinking + tool calls, text only). The standard
GGUF files are unrotated normal GGUF types and run on any recent llama.cpp
with muse-glimmer support (added August 2026; tested b13449, b13468 is the
nearest published prebuilt release).

Size ladder (LoyalAI/Loyal-Puli-1.5-30B-GGUF):
  TQ1_G   7.60 GB  packed ternary; needs patched llama.cpp (CPU + Apple Metal
                   kernels only - no CUDA), so NOT usable on Kaggle T4 GPUs
  Q4_K_M 16.94 GB  RECOMMENDED for 2xT4 (leaves room for 131K q8_0 KV cache)
  Q5_K_M 19.81 GB  tight but possible with reduced context
  Q6_K   22.87 GB  too tight with KV cache on 32 GB
  Q8_0   29.61 GB  does not fit with KV cache on 32 GB
"""

CFG = {
    "__PROJECT_NAME__": "Loyal-Puli-1.5-30B",
    "__MODEL_TYPE__": "llm",

    # --- model (downloaded ON KAGGLE) ---
    "__MODEL_REPO__": "LoyalAI/Loyal-Puli-1.5-30B-GGUF",
    "__MODEL_FILE__": "Loyal-Puli-1.5-30B-Q4_K_M.gguf",
    "__MODEL_SIZE_GB__": "16.94",
    "__MODEL_ALIAS__": "puli-1.5-30b",

    # --- llama.cpp: b13468 prebuilt (muse-glimmer support; b13449 tested by author) ---
    "__LLAMA_CPP_REPO__": "ggml-org/llama.cpp",
    "__LLAMA_BUILD__": "b13468",

    # --- runtime (2x T4, 32 GB total) ---
    "__CTX__": "131072",
    "__NGL__": "99",
    "__SPLIT_MODE__": "layer",
    # Puli's own sampling defaults: temp 1.0, top_p 0.95, top_k 64.
    "__EXTRA_ARGS__": "-b 512 -ub 512 -ctk q8_0 -ctv q8_0 -ts 1,1 --temp 1.0 --top-p 0.95 --top-k 64",
    "__FLASH_ATTN__": "on",

    # --- networking ---
    "__PORT__": "8080",
    "__CTL_PORT__": "8081",
    "__SERVE_MINUTES__": "660",

    # --- optional companions (none: text-only model, no mmproj/drafter) ---
    "__MMPROJ_FILE__": "",
    "__MMPROJ_SIZE_GB__": "",
    "__DRAFT_FILE__": "",
    "__DRAFT_SIZE_GB__": "",
}
