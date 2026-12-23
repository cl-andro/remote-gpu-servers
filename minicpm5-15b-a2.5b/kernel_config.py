"""Project config for MiniCPM5-15B-A2.5B (MoE, 15B total / 2.5B active) server.

The shared generator (../lib/make_kernel.py) reads `CFG` and writes
`notebook.ipynb`. Edit values here, then run:  ./ctr.sh push

OpenBMB's MiniCPM5-15B-A2.5B is an on-device-agent MoE with 28 layers:
layer 0 is a dense MLP and layers 1-27 are MoE (160 routed experts, top-16
plus one shared expert), with gated GQA attention (32 Q / 2 KV heads) and a
native 512k-token context.  It is text-only, supports hybrid thinking
(enabled by default), and is tuned for coding, tool use and mathematics.

Served with plain llama.cpp (`minicpm5_moe` architecture, added in b12847+;
the `b13640` default also carries the Dec 21 converter fixes and the
MiniCPM5 chat/tool dialect).  The default quant is the official **Q8_0**
(15.97 GB single file): near-lossless quality while still leaving room for
a 256k q8_0 KV cache on Kaggle's 2 x T4 (32 GB).

Size ladder:
  openbmb/MiniCPM5-15B-A2.5B-GGUF (official):
    BF16    30.03 GB
    Q8_0    15.97 GB   <- default here (best quality that fits comfortably)
    Q4_K_M   9.12 GB   (fast / low-memory alternative)
  bartowski/MiniCPM5-15B-A2.5B-GGUF (imatrix ladder):
    Q2_K     6.01 GB
    Q3_K_M   7.51 GB
    Q4_K_M   9.78 GB
    Q5_K_M  11.63 GB
    Q6_K    13.33 GB
    Q8_0    15.97 GB
"""

CFG = {
    "__PROJECT_NAME__": "MiniCPM5-15B-A2.5B",
    "__MODEL_TYPE__": "llm",

    # --- model (downloaded ON KAGGLE) ---
    "__MODEL_REPO__": "openbmb/MiniCPM5-15B-A2.5B-GGUF",
    "__MODEL_FILE__": "MiniCPM5-15B-A2.5B-Q8_0.gguf",
    "__MODEL_SIZE_GB__": "15.97",
    "__MODEL_ALIAS__": "minicpm5-15b-a2.5b,minicpm5-15b-a2-5b,minicpm5-15b-a2b",

    # --- llama.cpp ---
    # b13640 includes minicpm5_moe support (PR #32644) plus the MiniCPM5
    # dialect parser and Dec 21 conversion fixes.
    "__LLAMA_BUILD__": "b13640",
    "__LLAMA_CPP_REPO__": "ggml-org/llama.cpp",

    # --- runtime ---
    # Native window is 524,288. All 28 layers are full attention with 2 KV
    # heads x 128 head_dim:
    #   28 x 2 x 128 x (K + V) x 2 bytes (f16) = 28 KiB/token
    #   -> 7.0 GiB f16, ~3.7 GiB q8_0 at 256k; ~7.4 GiB q8_0 at 512k.
    # 256k at q8_0 KV fits with the 15.97 GB Q8_0 weights and comfortable
    # compute-buffer headroom on 2 x T4 (32 GB).  Set __CTX__=524288 for the
    # full native window (at the cost of a slower T4 prefill).
    "__CTX__": "262144",
    "__NGL__": "99",
    "__SPLIT_MODE__": "layer",
    # Quantized KV requires flash attention.  --min-p 0 is recommended by the
    # model authors (llama.cpp's default min_p=0.05 can drive repetition).
    # 28 layers split evenly 14/14 across the two T4s.
    "__EXTRA_ARGS__": "-b 512 -ub 512 -ctk q8_0 -ctv q8_0 --min-p 0 -ts 1,1",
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
