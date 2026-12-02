"""Project config for Unlimited-SVG server.
The shared generator (../lib/make_kernel.py) reads `CFG` and writes
`notebook.ipynb`. Edit values here, then run:  ./ctr.sh push
"""

CFG = {
    "__MODEL_TYPE__": "vllm",
    "__PROJECT_NAME__": "Unlimited-SVG",
    "__MODEL_REPO__": "baidu/Unlimited-SVG",
    "__MODEL_ALIAS__": "unlimited-svg",
    "__MAX_MODEL_LEN__": "32768",
    "__MIN_VRAM_GB__": "16",
    "__HF_TOKEN__": "",
    "__VLLM_EXTRA_ARGS__": "--served-model-name Unlimited-SVG --trust-remote-code --no-enable-prefix-caching --mm-processor-cache-gb 0 --limit-mm-per-prompt image=1 --max-model-len 32768 --max-num-seqs 1 --gpu-memory-utilization 0.8",
    "__PORT__": "8080",
    "__CTL_PORT__": "8081",
    "__SERVE_MINUTES__": "660",
}
