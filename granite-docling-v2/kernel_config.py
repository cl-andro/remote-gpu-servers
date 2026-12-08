"""Project config for Granite-Docling-V2 (document -> DocLang) server.

The shared generator (../lib/make_kernel.py) reads `CFG` and writes
`notebook.ipynb`. Edit values here, then run:  ./ctr.sh push

ibm-granite/granite-docling-v2-2b is a 2.68B vision-language model that turns
a page image into DocLang (XML with text, tables, formulas, code, pictures and
layout boxes). It is served by vLLM's NIGHTLY wheel with the Hugging Face
``transformers`` model implementation, because the released vLLM does not know
the ``granite_docling`` architecture yet.

Kaggle 2 x T4: the 5.4 GB BF16 checkpoint fits on one T4, so tensor-parallel
stays at 1 and card 1 is left idle. Turing has no bf16 arithmetic, so the serve
cell uses ``--dtype float16``.
"""

CFG = {
    "__PROJECT_NAME__": "Granite-Docling-V2",
    "__MODEL_TYPE__": "docling",

    # --- model (downloaded ON KAGGLE by vLLM) ---
    "__MODEL_REPO__": "ibm-granite/granite-docling-v2-2b",
    "__MODEL_ALIAS__": "granite-docling-v2",

    # --- vLLM nightly recipe from the model card ---
    "__MAX_MODEL_LEN__": "32768",
    "__DOCLING_MAX_TOKENS__": "16384",
    "__DOCLING_DTYPE__": "float16",
    "__DOCLING_MTP__": "1",
    "__DOCLING_GPU__": "0",
    "__VLLM_EXTRA_ARGS__": "",

    # --- networking ---
    "__PORT__": "8080",
    "__CTL_PORT__": "8081",
    "__SERVE_MINUTES__": "660",
}
