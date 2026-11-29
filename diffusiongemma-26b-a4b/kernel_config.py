"""Project config for Google DiffusionGemma-26B-A4B-it (block-diffusion LLM).

The shared generator (../lib/make_kernel.py) reads `CFG` and writes
`notebook.ipynb`. Edit values here, then run:  ./ctr.sh push

DiffusionGemma: 26B total / 4B active MoE backbone (Gemma 4) that generates
text by denoising a fixed 256-token canvas instead of decoding left-to-right.

Upstream llama.cpp has no ``diffusion-gemma`` architecture, so this project
builds a llama.cpp fork that does (ggml-org/llama.cpp#24427) and serves
``llama-diffusion-gemma-server`` (OpenAI-compatible). Q4_K_M GGUF from unsloth
(16.8 GB) fits on Kaggle dual T4 (~32 GB VRAM) with room for the encoder KV
cache; the diffusion state buffers stay small because the canvas is one block.
"""

CFG = {
    "__PROJECT_NAME__": "DiffusionGemma-26B-A4B",
    "__MODEL_TYPE__": "diffusion",

    # --- model (downloaded ON KAGGLE) ---
    "__MODEL_REPO__": "unsloth/diffusiongemma-26B-A4B-it-GGUF",
    "__MODEL_FILE__": "diffusiongemma-26B-A4B-it-Q4_K_M.gguf",
    "__MODEL_SIZE_GB__": "16.8",
    "__MODEL_ALIAS__": "diffusiongemma-26b-a4b",

    # --- llama.cpp fork with diffusion-gemma support (built ON KAGGLE) ---
    "__DIFF_REPO__": "lnigam/llama.cpp",
    "__DIFF_REF__": "nvidia-diffusion-gemma",
    "__DIFF_COMMIT__": "dd0cf04459b0c4f43aa6667dbc0879ac0cd50323",
    "__DIFF_TARGET__": "llama-diffusion-gemma-server",
    "__DIFF_STEPS__": "48",
    # Kaggle dual Tesla T4 -> compute capability 7.5
    "__CUDA_ARCHS__": "75",

    # --- runtime ---
    # Canvas is fixed at 256 tokens by the server; n_ctx only needs room for
    # the prompt plus a few canvases.
    "__CTX__": "16384",
    "__NGL__": "99",
    "__SPLIT_MODE__": "layer",
    # --no-diffusion-gpu-sampling: the fork's ggml_cuda_diffusion_sample_topk()
    # kernel aborts with "an illegal memory access" on sm75 (device 1, during
    # the stop-state D2H copy). The host path in the same binary is the
    # reference implementation and produces the same canvas; it is slower
    # (CPU top-k over 262k vocab x 256 positions x 48 steps).
    "__EXTRA_ARGS__": "--no-diffusion-gpu-sampling",
    "__FLASH_ATTN__": "off",

    # --- networking ---
    "__PORT__": "8080",
    "__CTL_PORT__": "8081",
    "__SERVE_MINUTES__": "660",

    # --- vision projector (not available as separate mmproj for this GGUF) ---
    "__MMPROJ_REPO__": "",
    "__MMPROJ_FILE__": "",
    "__MMPROJ_SIZE_GB__": "",
    "__DRAFT_FILE__": "",
    "__DRAFT_SIZE_GB__": "",
    "__PLE_REPO__": "",
    "__PLE_FILE__": "",
    "__PLE_SIZE_GB__": "",
}