"""Project config for SenseNova-Decision-4B structured decision server.

The shared generator (../lib/make_kernel.py) reads `CFG` and writes
`notebook.ipynb`. Edit values here, then run:  ./ctr.sh push

sensenova/SenseNova-Decision-4B is a 4B multimodal *decision* model, not a
chat LLM: a single forward pass returns structured JSON `answers` keyed by
question ID (choice probabilities, yes/no, ordinal score, bounding box, or
temporal segment) over text, images, or video. It is served by the upstream
OpenSenseNova/SenseNova-Decision HTTP server pinned to a known commit.

Weights: the official single-file `model.gguf` (9.11 GB, BF16 backbone +
FP16 vision encoder + decision heads) from
sensenova/SenseNova-Decision-4B-GGUF. The HTTP launcher at the pinned commit
expects one file (the split Q8/Q4 GGUFs need the two-file CLI form), so the
single-file release is the default.
"""

CFG = {
    "__PROJECT_NAME__": "SenseNova-Decision-4B",
    "__MODEL_TYPE__": "decision",

    # --- model (downloaded ON KAGGLE) ---
    "__MODEL_REPO__": "sensenova/SenseNova-Decision-4B-GGUF",
    "__MODEL_FILE__": "model.gguf",
    "__MODEL_SIZE_GB__": "9.11",
    "__MODEL_ALIAS__": "sensenova-decision-4b",

    # --- upstream inference server (built from source for T4 / sm_75) ---
    "__DECISION_REPO__": "OpenSenseNova/SenseNova-Decision",
    "__DECISION_COMMIT__": "6320962c3725325120cf174a84d2b77f2eb7ddbe",
    "__CTX__": "262144",

    # --- networking ---
    "__PORT__": "8080",
    "__CTL_PORT__": "8081",
    "__SERVE_MINUTES__": "660",
}
