"""Project config for NVIDIA Nemotron Labs Dory2.0-4B server.

The shared generator (../lib/make_kernel.py) reads `CFG` and writes
`notebook.ipynb`. Edit values here, then run:  ./ctr.sh push

Dory2.0 is a looped hybrid (Gated DeltaProduct + attention) model: a 24-layer
shared block is applied `dory2.num_loops` times per token (1..4). llama.cpp
support is in ggml-org/llama.cpp PR #32766 (not yet in a release), so this
project pins NVIDIA's validated fork/branch + commit and builds it from source
on Kaggle (sm_75 / Tesla T4).
"""

CFG = {
    "__PROJECT_NAME__": "Dory2.0-4B",
    "__MODEL_TYPE__": "llm",

    # --- model (downloaded ON KAGGLE) ---
    "__MODEL_REPO__": "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF",
    "__MODEL_FILE__": "NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf",
    "__MODEL_SIZE_GB__": "8.24",
    "__MODEL_ALIAS__": "dory-2.0-4b",

    # --- llama.cpp: Dory2 support (PR #32766) built from source ---
    "__LLAMA_CPP_REPO__": "shan18/llama.cpp",
    "__LLAMA_BUILD__": "nemotron-academia",
    "__LLAMA_COMMIT__": "c7a2009584dce855eb7dece379010e89f1ceb521",

    # --- runtime (2x T4, 32 GB total) ---
    "__CTX__": "262144",
    "__NGL__": "99",
    "__SPLIT_MODE__": "layer",
    # 2 loops + last_loop KV cache (one-loop KV footprint). Change
    # dory2.num_loops=1 for speed, 4 for highest accuracy.
    "__EXTRA_ARGS__": "-b 512 -ub 512 -fa on -ctk q8_0 -ctv q8_0 -ts 1,1 --reasoning on --temp 1.0 --top-p 0.95 --top-k 0 --min-p 0 --repeat-penalty 1 --no-context-shift --override-kv dory2.num_loops=int:2,dory2.recurrent_kv_cache_mode=str:last_loop",
    "__FLASH_ATTN__": "on",

    # --- networking ---
    "__PORT__": "8080",
    "__CTL_PORT__": "8081",
    "__SERVE_MINUTES__": "660",

    # --- optional companions ---
    "__MMPROJ_FILE__": "",
    "__MMPROJ_SIZE_GB__": "",
    "__DRAFT_FILE__": "",
    "__DRAFT_SIZE_GB__": "",
}
