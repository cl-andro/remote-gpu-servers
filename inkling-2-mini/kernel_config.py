"""Project config for Inkling-2-Mini multimodal vision-language server (Thinking Machines Lab).

The shared generator (../lib/make_kernel.py) reads `CFG` and writes
`notebook.ipynb`. Edit values here, then run:  ./ctr.sh push
"""

CFG = {
    "__PROJECT_NAME__": "Inkling-2-Mini",
    "__MODEL_TYPE__": "inkling-loop",

    # --- model (downloaded ON KAGGLE) ---
    "__MODEL_REPO__": "unsloth/Inkling-2-Mini-GGUF",
    "__MODEL_FILE__": "Inkling-2-Mini-UD-Q2_K_XL.gguf",
    "__MODEL_SIZE_GB__": "9.14",
    "__MODEL_ALIAS__": "inkling-2-mini",

    # --- llama.cpp (unslothai prebuilt: Turing MoE/FA kernels + DSpark + looped layout) ---
    "__LLAMA_CPP_REPO__": "unslothai/llama.cpp",
    "__LLAMA_BUILD__": "b12858-mix-86f7dbf",

    # --- runtime ---
    # 512K context with q8_0 KV cache + banded flash attention split across dual T4s
    # (~9.14 GB model + 0.50 GB DSpark + ~9.6 GB KV + compute across 30 GiB total VRAM),
    # giving OpenCode 392.7K usable context.
    "__CTX__": "524288",
    "__NGL__": "99",
    "__SPLIT_MODE__": "layer",
    "__EXTRA_ARGS__": "-b 2048 -ub 512 -fa on -ctk q8_0 -ctv q8_0 --tensor-split 0.5,0.5 --spec-type draft-dspark --spec-draft-n-max 2 --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0",
    "__FLASH_ATTN__": "on",

    # --- networking ---
    "__PORT__": "8080",
    "__CTL_PORT__": "8081",
    "__SERVE_MINUTES__": "660",

    # --- vision / multimodal projector + DSpark speculative drafter ---
    "__MMPROJ_FILE__": "",
    "__MMPROJ_SIZE_GB__": "",
    "__DRAFT_FILE__": "dspark-Inkling-2-Mini-Q8_0.gguf",
    "__DRAFT_SIZE_GB__": "0.50",
}