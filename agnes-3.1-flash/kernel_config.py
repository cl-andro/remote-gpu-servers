"""Project config for Agnes 3.1 Flash (42B-A4.4B MoE + 20B PLE + vision).

The shared generator (../lib/make_kernel.py) reads `CFG` and writes
`notebook.ipynb`. Edit values here, then run:  ./ctr.sh push

Agnes 3.1 Flash is a hybrid linear-attention (Gated DeltaNet) + sparse-attention
MoE vision-language model: ~42B total / ~4.4B active text params, a 20B
per-layer n-gram embedding table (host RAM), a 0.9B MTP module, a 0.45B ViT
vision encoder and a 1,048,576-token context.

The original BF16 checkpoint is 127.2 GB (37 shards) and needs ~84 GB of GPU
memory plus ~41 GB of host RAM -- not runnable on 2 x T4 (32 GB VRAM, ~29 GB
RAM). This project serves QMint's split GGUF tiers, which keep the 20B n-gram
table on the CPU via `-ot per_layer_token_embd=CPU` and leave the 42B-A4.4B
trunk on the GPUs.

Quant ladder (qmint-ai/Agnes-3.1-Flash-GGUF, trunk + PLE shard):
  QM-IQ4_XS-4bitPLE  23.69 + 11.52 GB   best fidelity; PLE host RAM is tight
  QM-IQ4_XS-2bitPLE  23.69 +  5.76 GB   <- default (near-lossless, 5.4 GiB PLE)
  QM-IQ4_XS-1bitPLE  23.69 +  2.88 GB   fastest all-GPU; leaves ~4 GiB VRAM
  QM-IQ3_S-1bitPLE   18.64 +  2.88 GB   max headroom (long ctx), slightly lower
  QM-IQ2_M-1bitPLE   16.13 +  2.88 GB   17.7 GiB fit; visible quality drops
"""

CFG = {
    "__PROJECT_NAME__": "Agnes-3.1-Flash",
    "__MODEL_TYPE__": "llm",

    # --- model (downloaded ON KAGGLE) ---
    "__MODEL_REPO__": "qmint-ai/Agnes-3.1-Flash-GGUF",
    "__MODEL_FILE__": "QM-IQ4_XS-2bitPLE/Agnes-3.1-Flash-QM-IQ4_XS-2bitPLE-00001-of-00002.gguf",
    "__MODEL_SIZE_GB__": "23.69",
    # Shard 2 is the 20B per-layer n-gram table (PLE); llama.cpp auto-loads the
    # sibling shard and `-ot per_layer_token_embd=CPU` keeps it in host RAM.
    "__EXTRA_MODEL_FILES__": "QM-IQ4_XS-2bitPLE/Agnes-3.1-Flash-QM-IQ4_XS-2bitPLE-00002-of-00002.gguf",
    "__MODEL_ALIAS__": "agnes-3.1-flash,agnes-3-1-flash,Agnes-3.1-Flash",

    # --- llama.cpp ---
    # b13879 is ahead of the qmint-verified commit 1d113fe (PR #34916 PLE
    # fixes + qwen4 pre-tokenizer). Uses prebuilt CUDA 12.8 asset, with the
    # shared source-build fallback if the release download fails.
    "__LLAMA_BUILD__": "b13879",
    "__LLAMA_CPP_REPO__": "ggml-org/llama.cpp",

    # --- runtime (2 x T4: ~30 GiB usable VRAM, ~29 GB host RAM) ---
    # 32k is the safe default with the 4-bit trunk. Raise to 131072/262144
    # only if there is VRAM headroom (or switch to QM-IQ3_S-1bitPLE).
    "__CTX__": "32768",
    "__NGL__": "99",
    "__SPLIT_MODE__": "layer",
    # `-ot ...=CPU` pins the 20B n-gram table to host RAM. `-ts 0.95,1.05`
    # gives GPU0 slightly fewer trunk layers because it also holds mmproj.
    # Sampling defaults match the model card (temp 1.0 / top_p 0.95 / top_k 20);
    # --min-p 0.0 stops llama.cpp's 0.05 default from overriding them.
    "__EXTRA_ARGS__": "-b 512 -ub 512 -ctk q8_0 -ctv q8_0 -ts 0.95,1.05 -ot per_layer_token_embd=CPU --min-p 0.0 --temp 1.0 --top-p 0.95 --top-k 20",
    "__FLASH_ATTN__": "on",

    # --- networking ---
    "__PORT__": "8080",
    "__CTL_PORT__": "8081",
    "__SERVE_MINUTES__": "660",

    # --- vision projector (F16 for T4 / sm_75; no native BF16) ---
    "__MMPROJ_REPO__": "Preyazz/Agnes-3.1-Flash-GGUF",
    "__MMPROJ_FILE__": "mmproj-Agnes-3.1-Flash-F16.gguf",
    "__MMPROJ_SIZE_GB__": "0.90",

    # MTP layer (blk.48) is preserved in the GGUFs but off by default; try
    # `--spec-type draft-mtp --spec-draft-n-max 2` in __EXTRA_ARGS__ if wanted.
    "__DRAFT_FILE__": "",
    "__DRAFT_SIZE_GB__": "",
    "__PLE_REPO__": "",
    "__PLE_FILE__": "",
    "__PLE_SIZE_GB__": "",
    "__ADAPTER_REPO__": "",
    "__ADAPTER_FILE__": "",
    "__ADAPTER_SIZE_GB__": "",
}
