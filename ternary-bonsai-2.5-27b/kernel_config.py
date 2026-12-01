"""Project config for Ternary-Bonsai-2.5-27B (Prism ML) server.

The shared generator (../lib/make_kernel.py) reads `CFG` and writes
`notebook.ipynb`. Edit values here, then run:  ./ctr.sh push
"""

CFG = {
    "__PROJECT_NAME__": "Ternary-Bonsai-2.5-27B",
    "__MODEL_TYPE__": "llm",

    # --- model (downloaded ON KAGGLE) ---
    "__MODEL_REPO__": "prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
    "__MODEL_FILE__": "Ternary-Bonsai-2.5-27B-Q2_0.gguf",
    "__MODEL_SIZE_GB__": "7.49",
    "__MODEL_ALIAS__": "ternary-bonsai-2.5-27b",

    # --- llama.cpp (b11556+ required for ternary Hadamard activation runtime) ---
    "__LLAMA_BUILD__": "b12676",

    # --- runtime ---
    "__CTX__": "131072",
    "__NGL__": "99",
    "__SPLIT_MODE__": "layer",
    # Speed: KV-cache q8 quant cuts decode cache bandwidth, big batch for
    # prefill, prompt cache-reuse makes agent resends ~free (same set as qwen-
    # coder-30b which runs ~75 t/s).
    "__EXTRA_ARGS__": "-b 2048 -ub 1024 -fa on -ctk q8_0 -ctv q8_0 --cache-reuse 256",
    "__FLASH_ATTN__": "on",

    # --- networking (avoid 8080/8081/8090-92 which belong to other services) ---
    "__PORT__": "8094",
    "__CTL_PORT__": "8095",
    "__SERVE_MINUTES__": "660",

    # --- optional vision projector (mmproj) ---
    "__MMPROJ_FILE__": "",
    "__MMPROJ_SIZE_GB__": "",
    "__DRAFT_FILE__": "",
    "__DRAFT_SIZE_GB__": "",
}