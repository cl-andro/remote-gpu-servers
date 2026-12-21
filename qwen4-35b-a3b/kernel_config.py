"""Project config for Qwen4-35B-A3B (MoE, 35B total / 3B active) server.

The shared generator (../lib/make_kernel.py) reads `CFG` and writes
`notebook.ipynb`. Edit values here, then run:  ./ctr.sh push

Qwen4-35B-A3B is served with plain llama.cpp from Unsloth's dynamic 2-bit
quant.  The two shards together are ~23.4 GB, which is the largest Qwen4 quant
that fits in Kaggle's 2 x T4 (2 x 16 GB) VRAM budget while leaving room for a
256k KV cache (native window is 1M; see the Context math section in README.md).

Size ladder (unsloth/Qwen4-35B-A3B-GGUF, 2 shards each):
  UD-IQ2_XXS 11.88 + 11.52 = 23.40 GB   <- default here
  UD-IQ2_XS  12.95 + 11.52 = 24.47 GB   (tight, swap in if quality matters)
  UD-IQ2_M   15.09 + 11.52 = 26.61 GB   (very tight on 32 GB with 256k ctx)
  UD-IQ3_S   18.29 + 11.52 = 29.81 GB   (does not fit: no room for KV cache)
  UD-Q4_K_XL 24.72 + 11.52 = 36.24 GB   (needs 48 GB+)
"""

CFG = {
    "__PROJECT_NAME__": "Qwen4-35B-A3B",
    "__MODEL_TYPE__": "llm",

    # --- model (downloaded ON KAGGLE) ---
    "__MODEL_REPO__": "unsloth/Qwen4-35B-A3B-GGUF",
    "__MODEL_FILE__": "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
    "__MODEL_SIZE_GB__": "11.88",
    # llama.cpp loads the siblings automatically; they still must be fetched.
    "__EXTRA_MODEL_FILES__": "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf",
    "__MODEL_ALIAS__": "qwen4-35b-a3b",

    # --- llama.cpp ---
    # b13045 knows LLM_ARCH_QWEN4EXP ("qwen4exp"); older builds refuse the file.
    "__LLAMA_BUILD__": "b13045",
    "__LLAMA_CPP_REPO__": "ggml-org/llama.cpp",

    # --- runtime ---
    # Native window is 1,048,576 (`qwen4exp.context_length`), but 1M does NOT
    # fit on 2 x 16 GB. Only 10 of the 41 blocks are full attention
    # (`full_attention_interval=4`), 2 KV heads x (256 K + 256 V) at
    # key/value_length 256, plus the QSA indexer key (4 x 128 mirrored):
    #
    #   f16  KV -> ~20.5 GB attention + ~10.2 GB indexer at 1M  (no)
    #   q8_0 KV -> ~10.9 GB attention + ~5.4 GB indexer at 1M   (no)
    #   q4_0 KV ->  ~5.8 GB attention + ~2.9 GB indexer at 1M   (no)
    #
    # Measured at 32k on the live run: GPU0 has ~2.7 GiB free, GPU1 ~7.8 GiB
    # (uneven because layer split puts 21 blocks + mmproj on card 0). 256k at
    # q8_0 needs ~4.3 GB of KV cache, ~2.1 GB of it on card 0 -> fits.
    # 512k at q8_0 needs ~8.6 GB (~4.3 GB on card 0) -> OOM.  For the literal
    # 1M you need >= 48 GB of VRAM (or UD-IQ1_S + q4_0 KV + --no-kv-offload,
    # which is slow but might squeeze into 32 GB).
    "__CTX__": "262144",
    "__NGL__": "99",
    "__SPLIT_MODE__": "layer",
    # Quantized KV requires flash attention.
    # Tensor split 1.05,1.0 compensates for 21 blocks+mmproj on GPU0 vs 20 on GPU1
    "__EXTRA_ARGS__": "-b 512 -ub 512 -ctk q8_0 -ctv q8_0 -ts 1.05,1.0",
    "__FLASH_ATTN__": "on",

    # --- networking ---
    "__PORT__": "8080",
    "__CTL_PORT__": "8081",
    "__SERVE_MINUTES__": "360",

    # --- vision projector (optional; ~0.9 GB) ---
    "__MMPROJ_REPO__": "unsloth/Qwen4-35B-A3B-GGUF",
    "__MMPROJ_FILE__": "mmproj-F16.gguf",
    "__MMPROJ_SIZE_GB__": "0.90",
    "__DRAFT_FILE__": "",
    "__DRAFT_SIZE_GB__": "",
    "__PLE_REPO__": "",
    "__PLE_FILE__": "",
    "__PLE_SIZE_GB__": "",
}
