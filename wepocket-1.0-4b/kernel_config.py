"""Project config for Tencent WePocketModel 1.0 4B (WePM) — vision+text MoLoRA server.

The shared generator (../lib/make_kernel.py) reads `CFG` and writes
`notebook.ipynb`. Edit values here, then run:  ./ctr.sh push

WePocketModel (WeChat AI / Tencent): 4.2B dense hybrid backbone (Qwen3.5 arch:
24 linear-attention/SSM layers + 8 full-attention layers) sharing a 24-layer
CLIP vision tower (768px patches, `qwen3vl_merger` projector). One model covers
three tasks — text generation, multimodal embeddings (MRL, 2048-d) and
structured decisions. Native 256K context.

Two notes on the weights:
  * `mradermacher/WePocketModel1.0-4B-GGUF` is used instead of Tencent's own
    GGUF bundle: Tencent's bundle ships the vision tower inside
    `multimodal-BF16.gguf` under a custom `unimodel_aux` architecture that no
    upstream llama.cpp build can load, while mradermacher's split is a standard
    `--mmproj` CLIP file plus a plain `qwen35` language model.
  * Flash attention stays off because the SSM (linear-attention) layers are not
    a flash-attention path — same choice as the other hybrid model here.
"""

CFG = {
    "__PROJECT_NAME__": "WePocketModel-1.0-4B",
    "__MODEL_TYPE__": "llm",

    # --- model (downloaded ON KAGGLE) ---
    "__MODEL_REPO__": "mradermacher/WePocketModel1.0-4B-GGUF",
    "__MODEL_FILE__": "WePocketModel1.0-4B.Q4_K_M.gguf",
    "__MODEL_SIZE_GB__": "2.74",
    "__MODEL_ALIAS__": "wepocket-1.0-4b",

    # --- llama.cpp ---
    "__LLAMA_BUILD__": "b12676",
    "__LLAMA_CPP_REPO__": "ggml-org/llama.cpp",

    # --- runtime ---
    # 256k native; 131k leaves ~4 GB of KV on dual T4 for this 3 GB model.
    "__CTX__": "131072",
    "__NGL__": "99",
    "__SPLIT_MODE__": "layer",
    "__EXTRA_ARGS__": "-b 512 -ub 512",
    "__FLASH_ATTN__": "off",

    # --- networking ---
    "__PORT__": "8080",
    "__CTL_PORT__": "8081",
    "__SERVE_MINUTES__": "660",

    # --- vision projector (CLIP tower + qwen3vl merger) ---
    "__MMPROJ_REPO__": "mradermacher/WePocketModel1.0-4B-GGUF",
    "__MMPROJ_FILE__": "WePocketModel1.0-4B.mmproj-Q8_0.gguf",
    "__MMPROJ_SIZE_GB__": "0.37",
    "__DRAFT_FILE__": "",
    "__DRAFT_SIZE_GB__": "",
    "__PLE_REPO__": "",
    "__PLE_FILE__": "",
    "__PLE_SIZE_GB__": "",
}