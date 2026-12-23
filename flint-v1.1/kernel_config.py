"""Project config for Recursive Flint 1.1 (MoE, 39.8B total / 2.5B active).

The shared generator (../lib/make_kernel.py) reads `CFG` and writes
`notebook.ipynb`. Edit values here, then run:  ./ctr.sh push

Flint 1.1 is Recursive's mixture-of-experts model for coding agents: 49
layers (2 dense + 47 MoE), 256 routed experts with top-6 active plus a shared
expert, 32 Q / 4 KV heads, 35 sliding-window layers (513-token window) and
14 full-attention layers, a documented 262,144-token context, and optional
model-decided reasoning.  It is text-only and released under Apache 2.0.

Served with plain llama.cpp (`flint` architecture, added in b13045-era
builds).  The default is Xylolabs' imatrix **IQ4_XS** (21.32 GB single file),
which gives 4-bit quality while leaving room for the 256k q8_0 KV cache on
Kaggle's 2 x T4 (32 GB).  Flint's full-attention cache is small for its size
because only 14 of the 49 layers keep an unbounded KV cache.

Size ladder (Xylolabs/flint-v1.1-GGUF, single file each):
  Q2_K      14.65 GB   (2-bit, lowest quality)
  Q3_K_M    19.10 GB   (3-bit)
  IQ4_XS    21.32 GB   <- default here (4-bit imatrix, best fit)
  Q4_K_S    22.69 GB   (4-bit, fits at shorter context)
  Q4_K_M    24.17 GB   (4-bit, ~32-64k context on 32 GB)
  Q5_K_M    28.31 GB   (too tight for 32 GB)
  Q6_K      32.72 GB   (needs 48 GB+)
  Q8_0      42.35 GB   (needs 64 GB+)

Alternative repos:
  unsloth/flint-v1.1-GGUF        UD-Q3_K_XL 18.54 GB, UD-Q4_K_XL 25.11 GB
  ggml-org/Flint-v1.1-GGUF       Q4_K_M 23.39 GB, Q8_0 42.35 GB
"""

CFG = {
    "__PROJECT_NAME__": "Flint-1.1-40B-A2.5B",
    "__MODEL_TYPE__": "llm",

    # --- model (downloaded ON KAGGLE) ---
    "__MODEL_REPO__": "Xylolabs/flint-v1.1-GGUF",
    "__MODEL_FILE__": "flint-v1.1-IQ4_XS.gguf",
    "__MODEL_SIZE_GB__": "21.32",
    "__MODEL_ALIAS__": "flint-v1.1,flint-v1-1,flint-1.1,flint",

    # --- llama.cpp ---
    # b13640 carries the `flint` architecture (PR #30928), its 1,024-expert
    # activation scaling, and the iterative Flint pre-tokenizer handlers.
    "__LLAMA_BUILD__": "b13640",
    "__LLAMA_CPP_REPO__": "ggml-org/llama.cpp",

    # --- runtime ---
    # Documented context is 262,144 tokens.  Only the 14 full-attention
    # layers grow with context (4 KV heads x 128 head_dim):
    #   14 x 4 x 128 x (K + V) x 2 bytes (f16) = 28 KiB/token
    #   -> 7.0 GiB f16, ~3.7 GiB q8_0 at 256k.
    # The 35 sliding-window layers keep only the last 513 tokens (~35 MiB
    # per request), so they are negligible.  With 19.86 GiB of IQ4_XS
    # weights, 256k q8_0 KV fits comfortably on 2 x T4.
    "__CTX__": "262144",
    "__NGL__": "99",
    "__SPLIT_MODE__": "layer",
    # q8_0 KV requires flash attention.  Batch 512 keeps T4 prefill sane.
    "__EXTRA_ARGS__": "-b 512 -ub 512 -ctk q8_0 -ctv q8_0 -ts 1,1",
    "__FLASH_ATTN__": "on",

    # --- networking ---
    "__PORT__": "8080",
    "__CTL_PORT__": "8081",
    "__SERVE_MINUTES__": "360",

    # --- optional companions (none: text-only model) ---
    "__MMPROJ_REPO__": "",
    "__MMPROJ_FILE__": "",
    "__MMPROJ_SIZE_GB__": "",
    "__DRAFT_FILE__": "",
    "__DRAFT_SIZE_GB__": "",
    "__PLE_REPO__": "",
    "__PLE_FILE__": "",
    "__PLE_SIZE_GB__": "",
    "__ADAPTER_REPO__": "",
    "__ADAPTER_FILE__": "",
    "__ADAPTER_SIZE_GB__": "",
}
