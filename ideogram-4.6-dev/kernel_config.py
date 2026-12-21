"""Project config for Ideogram 4.6 Dev image generation & editing server.

The shared generator (../lib/make_kernel.py) reads `CFG` and writes
`notebook.ipynb`. Edit values here, then run:  ./ctr.sh push
"""

CFG = {
    "__PROJECT_NAME__": "Ideogram 4.6 Dev",
    "__MODEL_TYPE__": "ideogram",

    # --- model (downloaded ON KAGGLE) ---
    "__MODEL_REPO__": "ideogram-ai/Ideogram-4.6-dev-fp8",
    "__MODEL_ALIAS__": "ideogram-4.6-dev",

    # --- networking ---
    "__PORT__": "8080",
    "__CTL_PORT__": "8081",
    "__SERVE_MINUTES__": "660",

    # --- default generation parameters ---
    "__DEFAULT_STEPS__": "28",
    "__DEFAULT_WIDTH__": "1024",
    "__DEFAULT_HEIGHT__": "1024",
}