"""Project config for Inkling-2-Mini-Caveling (llama.cpp GGUF) server.

The shared generator (../lib/make_kernel.py) reads `CFG` and writes
`notebook.ipynb`. Edit values here, then run:  ./ctr.sh push

This serves jimbothigpen/Inkling-2-Mini-Caveling-GSQ-RCO-GGUF with plain
llama.cpp.  The upstream base model is caveman-so/caveling-2-mini, but that
checkpoint is NVIDIA modelopt NVFP4 (F8_E4M3 + U8 block scales) which needs
Blackwell (sm_100+).  Kaggle T4 is sm_75, so only the GGUF conversions run
here.

Why llama.cpp and not the Scream-P100 ``ink2`` engine: ink2's gguf_min loader
accepts only F32/F16/BF16/I32/Q4_0/Q8_0/IQ4_NL/IQ3_XXS/NVFP4 tensors, while
this quant also contains Q5_K (output.weight), IQ1_S, IQ2_XXS/XS/S, IQ3_S and
type42 blocks.  llama.cpp b13045 knows ``LLM_ARCH_INKLING2_LOOP`` and loads it.

Quant ladder (same repo):
  IQ2_S       9.28 GB
  Q2_K_XL    10.07 GB
  IQ3_XXS    10.87 GB   <- default
  IQ3_S      11.64 GB
"""

CFG = {
    "__PROJECT_NAME__": "Inkling-2-Mini-Caveling",
    "__MODEL_TYPE__": "llm",

    # --- model (downloaded ON KAGGLE) ---
    "__MODEL_REPO__": "jimbothigpen/Inkling-2-Mini-Caveling-GSQ-RCO-GGUF",
    "__MODEL_FILE__": "Inkling-2-Mini-Caveling-GSQ-RCO-IQ3_XXS-attnQ8_0.gguf",
    "__MODEL_SIZE_GB__": "10.87",
    "__MODEL_ALIAS__": "inkling-2-mini-caveling",

    # --- llama.cpp ---
    "__LLAMA_BUILD__": "b13045",
    "__LLAMA_CPP_REPO__": "ggml-org/llama.cpp",

    # --- runtime ---
    # DSpark sidecar -> ~2x decode on top of the 10.87 GB model; 32k window
    # with quantized KV keeps the pair inside 2 x 16 GB.
    "__CTX__": "32768",
    "__NGL__": "99",
    "__SPLIT_MODE__": "layer",
    "__EXTRA_ARGS__": "-b 512 -ub 512 -ctk q8_0 -ctv q8_0 --no-mmap --spec-type draft-dspark",
    "__FLASH_ATTN__": "on",

    # --- networking ---
    "__PORT__": "8080",
    "__CTL_PORT__": "8081",
    "__SERVE_MINUTES__": "660",

    # --- vision projector + DSpark speculative drafter ---
    "__MMPROJ_REPO__": "jimbothigpen/Inkling-2-Mini-Caveling-GSQ-RCO-GGUF",
    "__MMPROJ_FILE__": "mmproj-Inkling-2-Mini-Q8_0.gguf",
    "__MMPROJ_SIZE_GB__": "0.35",
    "__DRAFT_FILE__": "dspark-Inkling-2-Mini-Q8_0.gguf",
    "__DRAFT_SIZE_GB__": "0.50",
    "__PLE_REPO__": "",
    "__PLE_FILE__": "",
    "__PLE_SIZE_GB__": "",
}
