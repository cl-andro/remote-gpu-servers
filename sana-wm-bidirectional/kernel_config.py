"""Project config for SANA-WM-bidirectional server.
The shared generator (../lib/make_kernel.py) reads `CFG` and writes
`notebook.ipynb`. Edit values here, then run:  ./ctr.sh push
"""

CFG = {
    "__MODEL_TYPE__": "sana-wm",
    "__PROJECT_NAME__": "SANA-WM-bidirectional",
    "__MODEL_ALIAS__": "sana-wm-bidirectional",
    "__SANA_INTRINSICS__": "pi3x",
    "__SANA_DEVICE_SPLIT__": "1",
    "__SANA_DEFAULT_FRAMES__": "81",
    "__SANA_DEFAULT_FPS__": "16",
    "__SANA_DEFAULT_STEPS__": "40",
    "__PORT__": "8080",
    "__CTL_PORT__": "8081",
    "__SERVE_MINUTES__": "660",
}
