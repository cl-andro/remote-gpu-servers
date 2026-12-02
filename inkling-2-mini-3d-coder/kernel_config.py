"""Project config for Inkling-2-Mini-3D-Coder server.
The shared generator (../lib/make_kernel.py) reads `CFG` and writes
`notebook.ipynb`. Edit values here, then run:  ./ctr.sh push
"""

CFG = {
    "__MODEL_TYPE__": "ink2",
    "__PROJECT_NAME__": "Inkling-2-Mini-3D-Coder",
    "__MODEL_ALIAS__": "inkling-2-mini-3d-coder",
    "__CTX__": "500000",
    "__INK2_REF__": "b9e9c66b4f986d2fa78f588a64829dd01865281d",
    "__INK2_ARCH__": "75",
    "__INK2_DRAFTER__": "dspark",
    "__INK2_PICTURES__": "0",
    "__PORT__": "8080",
    "__CTL_PORT__": "8081",
    "__SERVE_MINUTES__": "660",
}
