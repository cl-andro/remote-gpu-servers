"""Project config for Nemotron-Labs-Cascade-3-30B-A3B server.

The shared generator (../lib/make_kernel.py) reads `CFG` and writes
`notebook.ipynb`. Edit values here, then run:  ./ctr.sh push

NVIDIA's Nemotron-Labs-Cascade-3-30B-A3B is a 31.6B-parameter hybrid MoE
(~3B active per token) with 52 layers: 23 Mamba-2, 23 MoE (128 routed experts,
top-6 + 1 shared) and 6 full-attention layers (32 Q / 2 KV heads).  It is
text-only, thinking-mode-first, and tuned for agentic coding, tool use and
reasoning, with a native 1M-token context window.

Served with plain llama.cpp (`nemotron_h_moe` architecture) from
NetProjects' LayerFit GGUF, quantized from the BF16 weights with an
importance matrix.  The default quant is the single-file **LayerFit-IQ4_NL**
(~17.98 GB), which leaves >10 GB of VRAM free on Kaggle's 2 x T4 (32 GB)
for a 256k KV cache and compute buffers.

Size ladder (netprojects/Nemotron-Labs-Cascade-3-30B-A3B-GGUF, single file each):
  LayerFit-Q2_0      9.72 GB   (2-bit, Mac/very low memory, needs b11960+)
  LayerFit-Q2_0_M   13.85 GB   (mixed Q2_0/IQ4_NL experts, needs b11960+)
  LayerFit-IQ4_NL   17.98 GB   <- default here (best quality/size fit)
  IQ4_NL            17.98 GB   (same layout, without LayerFit rounding)
  LayerFit-Q4_K_XL  22.83 GB   (higher quality, tight with large KV cache)
  Q5_K_M            26.04 GB   (too tight for 32 GB with KV + buffers)
  Q8_0              33.59 GB   (needs 48 GB+)
"""

CFG = {
    "__PROJECT_NAME__": "Nemotron-Labs-Cascade-3-30B-A3B",
    "__MODEL_TYPE__": "llm",

    # --- model (downloaded ON KAGGLE) ---
    "__MODEL_REPO__": "netprojects/Nemotron-Labs-Cascade-3-30B-A3B-GGUF",
    "__MODEL_FILE__": "Nemotron-Labs-Cascade-3-30B-A3B-LayerFit-IQ4_NL.gguf",
    "__MODEL_SIZE_GB__": "17.98",
    "__MODEL_ALIAS__": "nemotron-cascade-3,nemotron-cascade-3-30b-a3b,nemotron-labs-cascade-3-30b-a3b",

    # --- llama.cpp ---
    # b13045 carries the `nemotron_h_moe` arch used by the Cascade-3 GGUFs
    # (an older build than the conversion commit 59b7165 will refuse it).
    "__LLAMA_BUILD__": "b13045",
    "__LLAMA_CPP_REPO__": "ggml-org/llama.cpp",

    # --- runtime ---
    # Native window is 1,048,576 (`nemotron_h_moe.context_length`), and only
    # 6 of the 52 layers are full attention. Per token the KV cache is:
    #   6 layers x 2 KV heads x 128 head_dim x (K + V) x 2 bytes (f16)
    #   = 6 KiB/token  ->  ~1.5 GiB at 256k, ~6 GiB at 1M.
    # The 23 Mamba-2 layers keep a constant-size recurrent state per sequence,
    # not a per-token cache.  With 17.98 GB of weights, 256k at f16 KV fits
    # comfortably on 2 x T4 (32 GB) and even 1M would fit with q8_0 KV.
    "__CTX__": "262144",
    "__NGL__": "99",
    "__SPLIT_MODE__": "layer",
    # Flash attention is on: it keeps long-context attention buffers small
    # (non-FA materializes n_kv x n_tokens scores) and is required if KV is
    # quantized. Tensor split 1,1 balances the 52 layers across both T4s.
    "__EXTRA_ARGS__": "-b 512 -ub 512 -ts 1,1",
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
