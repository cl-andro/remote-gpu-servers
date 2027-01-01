"""Project config for Qwen4-35B-A3B UD-Q2_K_XL (MoE, 35B total / 3B active) server.

The shared generator (../lib/make_kernel.py) reads `CFG` and writes
`notebook.ipynb`. Edit values here, then run:  ./ctr.sh push

This is the Unsloth Dynamic v3.5 `UD-Q2_K_XL` variant of Qwen4-35B-A3B, served
with plain llama.cpp on Kaggle 2 x T4. The folder is two shards: the 16.16 GB
trunk (GPU: ~14.90 GB blocks + 0.11 GB output = ~15.0 GB, plus 0.29 GB
token_embd kept in host RAM) and the 11.52 GB per-layer n-gram table (PLE,
also host RAM). See README.md for the full memory/context math.

Current sizes (unsloth/Qwen4-35B-A3B-GGUF, 2 shards each):
  UD-IQ1_S   10.37 + 11.52 = 21.89 GB
  UD-IQ2_XXS 12.40 + 11.52 = 23.92 GB   (existing qwen4-35b-a3b default)
  UD-IQ2_XS  13.00 + 11.52 = 24.52 GB
  UD-IQ2_M   15.09 + 11.52 = 26.61 GB
  UD-Q2_K_XL 16.16 + 11.52 = 27.68 GB   <- default here (Dynamic v3.5)
  UD-IQ3_XXS 17.30 + 11.52 = 28.82 GB
  UD-IQ3_S   18.37 + 11.52 = 29.89 GB
  UD-Q3_K_XL 19.36 + 11.52 = 30.88 GB
  UD-Q4_K_XL 25.10 + 11.52 = 36.62 GB   (needs 48 GB+ of VRAM)
"""

CFG = {
    "__PROJECT_NAME__": "Qwen4-35B-A3B-UD-Q2_K_XL",
    "__MODEL_TYPE__": "llm",

    # --- model (downloaded ON KAGGLE) ---
    "__MODEL_REPO__": "unsloth/Qwen4-35B-A3B-GGUF",
    "__MODEL_FILE__": "UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf",
    "__MODEL_SIZE_GB__": "16.16",
    # Shard 2 is the 11.52 GB per-layer n-gram table (PLE). llama.cpp auto-loads
    # the sibling shard and keeps both token_embd and per_layer_token_embd in
    # host RAM for qwen4exp.
    "__EXTRA_MODEL_FILES__": "UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf",
    "__MODEL_ALIAS__": "qwen4-35b-a3b-ud-q2-k-xl,Qwen4-35B-A3B-UD-Q2_K_XL",

    # --- llama.cpp ---
    # b13879 carries Qwen4 (`qwen4exp`) + the PLE/n-gram fixes (qmint verified
    # 1d113fe; b13045 is the older minimum for qwen4exp).
    "__LLAMA_BUILD__": "b13879",
    "__LLAMA_CPP_REPO__": "ggml-org/llama.cpp",

    # --- runtime (2 x T4: ~30 GiB usable VRAM, ~29 GB host RAM) ---
    # GPU weights are only ~15.0 GB (shard 1 trunk + output); the 11.52 GB PLE
    # table and 0.29 GB token_embd stay in host RAM. 256k at q8_0 KV costs
    # ~4.28 GB total (~2.1 GB/card at layer split), leaving ~5 GiB/card for
    # compute buffers + CUDA overhead (see README Context math).
    "__CTX__": "262144",
    "__NGL__": "99",
    "__SPLIT_MODE__": "layer",
    # Quantized KV requires flash attention. Tensor split matches the existing
    # qwen4 project (21 blocks + mmproj on GPU0 vs 20 blocks on GPU1).
    "__EXTRA_ARGS__": "-b 512 -ub 512 -ctk q8_0 -ctv q8_0 -ts 1.05,1.0",
    "__FLASH_ATTN__": "on",

    # --- networking ---
    "__PORT__": "8080",
    "__CTL_PORT__": "8081",
    "__SERVE_MINUTES__": "360",

    # --- vision projector (optional; ~0.90 GB) ---
    "__MMPROJ_REPO__": "unsloth/Qwen4-35B-A3B-GGUF",
    "__MMPROJ_FILE__": "mmproj-F16.gguf",
    "__MMPROJ_SIZE_GB__": "0.90",

    # MTP layer (blk.40) is preserved in the GGUFs but left off by default.
    "__DRAFT_FILE__": "",
    "__DRAFT_SIZE_GB__": "",
    "__PLE_REPO__": "",
    "__PLE_FILE__": "",
    "__PLE_SIZE_GB__": "",
    "__ADAPTER_REPO__": "",
    "__ADAPTER_FILE__": "",
    "__ADAPTER_SIZE_GB__": "",
}
