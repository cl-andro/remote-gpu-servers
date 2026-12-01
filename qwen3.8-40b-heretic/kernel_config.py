"""Project config for Qwen 3.8 40B Ultimate Heretic Uncensored vision-language server.

The shared generator (../lib/make_kernel.py) reads `CFG` and writes
`notebook.ipynb`. Edit values here, then run:  ./ctr.sh push
"""

CFG = {
    "__PROJECT_NAME__": "Qwen 3.8 40B Heretic",
    "__MODEL_TYPE__": "llm",

    # --- model (downloaded ON KAGGLE) ---
    "__MODEL_REPO__": "mradermacher/Qwen3.8-40B-Ultimate-Heretic-Uncensored-i1-GGUF",
    "__MODEL_FILE__": "Qwen3.8-40B-Ultimate-Heretic-Uncensored.i1-Q3_K_S.gguf",
    "__MODEL_SIZE_GB__": "17.5",
    "__MODEL_ALIAS__": "qwen3.8-40b-heretic",

    # --- llama.cpp ---
    "__LLAMA_BUILD__": "b12676",

    # --- runtime ---
    "__CTX__": "32768",          # safe for dual 15GB T4 with KV-quant + big batch
    "__NGL__": "99",
    "__SPLIT_MODE__": "layer",
    "__EXTRA_ARGS__": "-b 2048 -ub 1024 -fa on -ctk q8_0 -ctv q8_0 --cache-reuse 256",
    "__FLASH_ATTN__": "on",

    # --- networking (avoid 8080/8081 which collide with other local services) ---
    "__PORT__": "8090",
    "__CTL_PORT__": "8091",
    "__SERVE_MINUTES__": "660",

    # --- vision projector (file not present in the -i1 repo -> disabled) ---
    "__MMPROJ_REPO__": "",
    "__MMPROJ_FILE__": "",
    "__MMPROJ_SIZE_GB__": "",
    "__DRAFT_FILE__": "",
    "__DRAFT_SIZE_GB__": "",
}