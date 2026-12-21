"""Project config for Muse Glimmer 1.5 30B (dense vision, 30B) server.

The shared generator (../lib/make_kernel.py) reads `CFG` and writes
`notebook.ipynb`. Edit values here, then run:  ./ctr.sh push

Muse Glimmer 1.5 is Meta's 30B dense vision-language model with 1M+ context,
video input, and controllable reasoning effort. Served via llama.cpp with
Unsloth Dynamic GGUFs.

Best quant for 2×T4 (32 GB VRAM):
  UD-Q4_K_XL   15.7 GB  + mmproj-Q4_K_M 1.66 GB + dflash-Q4_K_M 1.88 GB = 19.2 GB
  Leaves ~12.8 GB for KV cache at 256k context.

Size ladder (unsloth/Muse-Glimmer-1.5-30B-GGUF):
  UD-IQ2_XXS   10.7 GB  (2-bit, visible quality loss)
  UD-IQ2_XS    11.5 GB  (2-bit)
  UD-IQ2_M     12.3 GB  (2-bit)
  UD-Q2_K_XL   12.4 GB  (2-bit K-quant)
  UD-IQ3_XXS   13.1 GB  (3-bit)
  UD-IQ3_M     13.4 GB  (3-bit)
  UD-Q3_K_XL   14.1 GB  (3-bit K-quant)
  UD-IQ4_XS    15.7 GB  (4-bit)
  NVFP4        16.4 GB  (Meta's QAT 4-bit, near-lossless)
  UD-Q4_K_XL   15.7 GB  (4-bit K-quant, RECOMMENDED)
  UD-Q5_K_M    19.2 GB  (5-bit)
  UD-Q5_K_L    19.8 GB  (5-bit)
  UD-Q5_K_XL   21.8 GB  (5-bit)
  UD-Q6_K_XL   26.2 GB  (6-bit, tight on 32 GB)
  Q8_0         29.6 GB  (8-bit, needs 48 GB+)
  BF16         55.7 GB  (16-bit, needs 80 GB+)

mmproj options:
  mmproj-Q4_K_M  1.66 GB  (matches UD-Q4_K_XL, RECOMMENDED)
  mmproj-Q8_0    2.06 GB  (higher quality)
  mmproj-BF16    3.85 GB  (full precision)

DFlash-2 drafter (speculative decoding, ~2.8B params, 5 layers):
  dflash-Q4_K_M  1.88 GB  (matches UD-Q4_K_XL)
  dflash-NVFP4   ~1.9 GB
  dflash-Q8_0    ~2.9 GB
  dflash-BF16    ~5.5 GB
"""

CFG = {
    # --- project ---
    "__PROJECT_NAME__": "Muse-Glimmer-1.5-30B",
    "__MODEL_ALIAS__": "muse-glimmer-1.5-30b",
    "__MODEL_TYPE__": "llm",

    # --- model (downloaded ON KAGGLE) ---
    "__MODEL_REPO__": "unsloth/Muse-Glimmer-1.5-30B-GGUF",
    "__MODEL_FILE__": "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf",
    "__MODEL_SIZE_GB__": "15.7",
    "__LLAMA_BUILD__": "b13045",  # llama.cpp build with muse-glimmer support
    "__LLAMA_CPP_REPO__": "ggml-org/llama.cpp",

    # --- runtime ---
    # Native context is 1,048,576. 256k fits comfortably on 2×T4 with 4-bit KV.
    "__CTX__": "262144",
    "__NGL__": "99",
    "__SPLIT_MODE__": "layer",
    # Quantized KV requires flash attention. Tensor split 1,1 for dense model.
    "__EXTRA_ARGS__": "-b 512 -ub 512 -ctk q8_0 -ctv q8_0 -ts 1,1",
    "__FLASH_ATTN__": "on",

    # --- networking ---
    "__PORT__": "8080",
    "__CTL_PORT__": "8081",
    "__SERVE_MINUTES__": "360",  # 6 hours (reduced from 11h to be pool-friendly)

    # --- vision projector (required for images/video) ---
    "__MMPROJ_REPO__": "unsloth/Muse-Glimmer-1.5-30B-GGUF",
    "__MMPROJ_FILE__": "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
    "__MMPROJ_SIZE_GB__": "1.66",

    # --- speculative drafter (DFlash-2, optional but recommended) ---
    "__DRAFT_FILE__": "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
    "__DRAFT_SIZE_GB__": "1.88",

    # --- unused companions ---
    "__PLE_REPO__": "",
    "__PLE_FILE__": "",
    "__PLE_SIZE_GB__": "",
    "__ADAPTER_REPO__": "",
    "__ADAPTER_FILE__": "",
    "__ADAPTER_SIZE_GB__": "",
}