"""Project config for Qwen4-35B-A3B-Uncensored (MoE, 35B total / 3B active) server.

The shared generator (../lib/make_kernel.py) reads `CFG` and writes
`notebook.ipynb`. Edit values here, then run:  ./ctr.sh push

Qwen4-35B-A3B-Uncensored is served with plain llama.cpp from AtomicChat's
abliterated GGUFs (refusal direction removed at scale 1.8 via imatrix).
The default quant is the single-file **AD-IQ2_XXS** (~23.14 GB), the largest
uncensored quant that fits in Kaggle's 2 x T4 (2 x 16 GB) VRAM budget while
leaving room for a 256k KV cache (native window is 1M; see Context math in README).

Size ladder (AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF, 2 shards each):
  AD-IQ2_XXS   11.62 + 11.52 = 23.14 GB   <- default here (0/20 EN refusals, 0/20 XSTest)
  AD-IQ2_XS    12.71 + 11.52 = 24.23 GB   (tight, 0/20 EN, 0/20 XSTest)
  AD-IQ3_S     19.57 + 11.52 = 31.09 GB   (does not fit: no room for KV cache)
  AD-IQ4_XS    22.63 + 12.80 = 35.43 GB   (needs 48 GB+)
  AD-Q4_K_M    24.50 + 14.08 = 38.58 GB   (needs 48 GB+)
  AD-Q5_K_M    28.29 + 15.36 = 43.65 GB   (needs 48 GB+)
  AD-Q6_K      32.38 + 21.76 = 54.14 GB   (needs 80 GB+)
  Q8_0         38.23 + 21.76 = 59.99 GB   (needs 96 GB+)

NOTE: AtomicChat split every GGUF into two `-00001-of-00002` /
`-00002-of-00002` shards on 21 Dec 2026; the old single-file names
(e.g. `...AD-IQ2_XXS.gguf`) now 404 on Hugging Face.

Also available: LoRA adapter (102 MB) for applying the edit to BF16 base,
and F16/BF16 vision projectors (mmproj-Qwen4-35B-A3B-F16.gguf,
mmproj-Qwen4-35B-A3B-BF16.gguf).
"""

CFG = {
    # --- project ---
    "__PROJECT_NAME__": "qwen4-35b-a3b-uncensored",

    # --- model identity ---
    "__MODEL_ALIAS__": "qwen4-35b-a3b-uncensored",
    "__MODEL_TYPE__": "llm",
    "__MODEL_REPO__": "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
    "__MODEL_FILE__": "Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00001-of-00002.gguf",
    "__MODEL_SIZE_GB__": "11.62",
    # llama.cpp loads the sibling shard automatically; it still must be fetched.
    # Together: 11.62 + 11.52 = 23.14 GB.
    "__EXTRA_MODEL_FILES__": "Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00002-of-00002.gguf",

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

    # --- vision projector (optional; ~0.86 GB) ---
    "__MMPROJ_REPO__": "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
    "__MMPROJ_FILE__": "mmproj-Qwen4-35B-A3B-F16.gguf",
    "__MMPROJ_SIZE_GB__": "0.86",
    "__DRAFT_FILE__": "",
    "__DRAFT_SIZE_GB__": "",
    "__PLE_REPO__": "",
    "__PLE_FILE__": "",
    "__PLE_SIZE_GB__": "",
}