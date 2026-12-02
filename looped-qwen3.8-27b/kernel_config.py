"""Project config for Looped-Qwen3.8-27B server.
The shared generator (../lib/make_kernel.py) reads `CFG` and writes
`notebook.ipynb`. Edit values here, then run:  ./ctr.sh push
"""

CFG = {
    "__MODEL_TYPE__": "vllm",
    "__PROJECT_NAME__": "Looped-Qwen3.8-27B",
    "__MODEL_REPO__": "Qwen/Qwen3.8-27B",
    "__MODEL_ALIAS__": "looped-qwen3.8-27b",
    "__MAX_MODEL_LEN__": "81920",
    "__MIN_VRAM_GB__": "48",
    "__HF_TOKEN__": "",
    "__PORT__": "8080",
    "__CTL_PORT__": "8081",
    "__SERVE_MINUTES__": "660",
}
