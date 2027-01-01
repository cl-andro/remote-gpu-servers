"""Project config for Agent-Venus-35BA3B (MoE 35B / 3B active + vision) server.

The shared generator (../lib/make_kernel.py) reads `CFG` and writes
`notebook.ipynb`. Edit values here, then run:  ./ctr.sh push

Agent-Venus-35BA3B is inclusionAI's agentic multimodal fine-tune of
Qwen/Qwen4-35B-A3B (40 layers, 256 routed experts top-8, hybrid linear
attention + sparse full attention, 1,048,576 native context). The original
BF16 checkpoint is ~113 GB, so this project serves Xylolabs' single-file
`IQ4_XS` GGUF on Kaggle 2 x T4 with llama.cpp `b13879`.

Memory split for IQ4_XS (from Xylolabs accuracy-by-size.csv + GGUF header):
  GPU weights : ~18.88 GB (trunk 18.53 GB + output 0.35 GB; 17.58 GiB)
  host RAM    : ~11.52 GB per-layer n-gram table (IQ4_NL) + 0.54 GB token_embd
  not loaded  : ~0.52 GB MTP draft block blk.40 (only with speculative decoding)
  mmproj      : 0.61 GB Q8_0 vision projector (F16/Q8_0 for T4 sm_75)

Quant ladder (Xylolabs/Agent-Venus-35BA3B-GGUF, all single-file):
  Q6_K     52.999 GB  on-card 29.761 GB  top1 93.26%  (too big for 32 GB)
  Q5_K_M   41.849 GB  on-card 25.348 GB  top1 92.48%  (tight, needs 32 GB+)
  Q4_K_M   35.946 GB  on-card 23.285 GB  top1 91.40%  (tight on 2xT4)
  IQ4_XS   31.584 GB  on-card 18.923 GB  top1 89.56%  <- default here
  IQ3_M    29.914 GB  on-card 17.253 GB  top1 88.66%
  IQ3_S    28.354 GB  on-card 15.693 GB  top1 87.62%
  IQ3_XXS  27.276 GB  on-card 14.615 GB  top1 86.82%
  Q2_K_XL  26.207 GB  on-card 13.546 GB  top1 85.82%  (best for long context)
"""

CFG = {
    "__PROJECT_NAME__": "Agent-Venus-35BA3B",
    "__MODEL_TYPE__": "llm",

    # --- model (downloaded ON KAGGLE) ---
    "__MODEL_REPO__": "Xylolabs/Agent-Venus-35BA3B-GGUF",
    "__MODEL_FILE__": "Agent-Venus-35BA3B-IQ4_XS.gguf",
    "__MODEL_SIZE_GB__": "31.58",
    # Single-file GGUF: the 11.52 GB PLE/ngram table is inside the file and
    # stays in host RAM automatically for qwen4exp (no sibling shard needed).
    "__EXTRA_MODEL_FILES__": "",
    "__MODEL_ALIAS__": "agent-venus-35b-a3b,agent-venus-35ba3b,Agent-Venus-35BA3B",

    # --- llama.cpp ---
    # Xylolabs requires b13681+ for these GGUFs; b13879 is the newer build that
    # carries qwen4exp + PLE fixes and has a prebuilt CUDA 12.8 release.
    "__LLAMA_BUILD__": "b13879",
    "__LLAMA_CPP_REPO__": "ggml-org/llama.cpp",

    # --- runtime (2 x T4: ~30 GiB usable VRAM, ~29 GB host RAM) ---
    # Native context is 1,048,576, but 128k is the safe default with IQ4_XS:
    # q8_0 KV costs ~2.14 GB at 128k (qwen4exp only has 10 full-attention
    # blocks). Raise to 262144 if there is VRAM headroom, or switch to Q2_K_XL
    # for 256k-512k. GPU0 takes fewer blocks because it also carries mmproj.
    "__CTX__": "131072",
    "__NGL__": "99",
    "__SPLIT_MODE__": "layer",
    # Sampling defaults match the Agent-Venus model card (temp 1.0 / top_p
    # 0.95 / top_k 20); --min-p 0.0 stops llama.cpp's 0.05 default from
    # overriding them.
    "__EXTRA_ARGS__": "-b 512 -ub 512 -ctk q8_0 -ctv q8_0 -ts 0.95,1.05 --min-p 0.0 --temp 1.0 --top-p 0.95 --top-k 20",
    "__FLASH_ATTN__": "on",

    # --- networking ---
    "__PORT__": "8080",
    "__CTL_PORT__": "8081",
    "__SERVE_MINUTES__": "660",

    # --- vision projector (Q8_0 for T4 / sm_75; BF16 is 0.90 GB) ---
    "__MMPROJ_REPO__": "Xylolabs/Agent-Venus-35BA3B-GGUF",
    "__MMPROJ_FILE__": "mmproj-Agent-Venus-35BA3B-Q8_0.gguf",
    "__MMPROJ_SIZE_GB__": "0.61",

    # MTP layer (blk.40) is present but off by default.
    "__DRAFT_FILE__": "",
    "__DRAFT_SIZE_GB__": "",
    "__PLE_REPO__": "",
    "__PLE_FILE__": "",
    "__PLE_SIZE_GB__": "",
    "__ADAPTER_REPO__": "",
    "__ADAPTER_FILE__": "",
    "__ADAPTER_SIZE_GB__": "",
}
