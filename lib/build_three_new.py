#!/usr/bin/env python3
"""Generate the three new project folders (config + metadata + ctr.sh + notebook)."""
import json
import os
import stat
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CTR_SCRIPT = """#!/usr/bin/env bash
# Thin wrapper: all logic lives in ../lib/ctr.sh (shared by every project).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$HERE/../lib/ctr.sh" --project "$HERE" "$@"
"""


def cfg_file(proj, name, cfg):
    cfg_path = os.path.join(ROOT, proj, "kernel_config.py")
    lines = [
        '"""Project config for %s server.\n' % name,
        "The shared generator (../lib/make_kernel.py) reads `CFG` and writes\n",
        "`notebook.ipynb`. Edit values here, then run:  ./ctr.sh push\n",
        '"""\n\n',
        "CFG = {\n",
    ]
    for k, v in cfg.items():
        lines.append('    "%s": "%s",\n' % (k, v))
    lines.append("}\n")
    with open(cfg_path, "w") as f:
        f.writelines(lines)
    print("  [OK] %s" % cfg_path)


def meta_file(proj, title):
    meta = {
        "id": "zkmohammad/%s" % title,
        "title": title,
        "code_file": "notebook.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "machine_shape": "NvidiaTeslaT4",
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    with open(os.path.join(ROOT, proj, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
    print("  [OK] kernel-metadata.json (%s)" % proj)


def ctr_file(proj):
    p = os.path.join(ROOT, proj, "ctr.sh")
    with open(p, "w") as f:
        f.write(CTR_SCRIPT)
    st = os.stat(p)
    os.chmod(p, st.st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    print("  [OK] ctr.sh (%s)" % proj)


def build_notebook(proj):
    subprocess.run([sys.executable, os.path.join(ROOT, "lib/make_kernel.py"), os.path.join(ROOT, proj)],
                   check=True)


PROJECTS = {
    "inkling-2-mini-uncensored": {
        "title": "inkling-2-mini-uncensored-server",
        "cfg": {
            "__MODEL_TYPE__": "ink2",
            "__PROJECT_NAME__": "Inkling-2-Mini-Uncensored",
            "__MODEL_ALIAS__": "inkling-2-mini-uncensored",
            "__CTX__": "65536",
            "__INK2_REF__": "b9e9c66b4f986d2fa78f588a64829dd01865281d",
            "__INK2_ARCH__": "75",
            "__INK2_DRAFTER__": "dspark",
            "__INK2_PICTURES__": "0",
            "__PORT__": "8080",
            "__CTL_PORT__": "8081",
            "__SERVE_MINUTES__": "660",
        },
    },
    "inkling-2-mini-3d-coder": {
        "title": "inkling-2-mini-3d-coder-server",
        "cfg": {
            "__MODEL_TYPE__": "ink2",
            "__PROJECT_NAME__": "Inkling-2-Mini-3D-Coder",
            "__MODEL_ALIAS__": "inkling-2-mini-3d-coder",
            "__CTX__": "65536",
            "__INK2_REF__": "b9e9c66b4f986d2fa78f588a64829dd01865281d",
            "__INK2_ARCH__": "75",
            "__INK2_DRAFTER__": "dspark",
            "__INK2_PICTURES__": "0",
            "__PORT__": "8080",
            "__CTL_PORT__": "8081",
            "__SERVE_MINUTES__": "660",
        },
    },
    "looped-qwen3.8-27b": {
        "title": "looped-qwen3.8-27b-server",
        "cfg": {
            "__MODEL_TYPE__": "vllm",
            "__PROJECT_NAME__": "Looped-Qwen3.8-27B",
            "__MODEL_REPO__": "Qwen/Qwen3.8-27B",
            "__MODEL_ALIAS__": "looped-qwen3.8-27b",
            "__MAX_MODEL_LEN__": "81920",
            "__MIN_VRAM_GB__": "48",
            "__HF_TOKEN__": "",
            "__PORT__": "8080",
            "__CTL_PORT__": "8081",
            "__SERVE_MINUTES__": "660",
        },
    },
    "sana-wm-bidirectional": {
        "title": "sana-wm-bidirectional-server",
        "cfg": {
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
        },
    },
}


def main():
    for proj, info in PROJECTS.items():
        proj_dir = os.path.join(ROOT, proj)
        os.makedirs(proj_dir, exist_ok=True)
        print("processing %s -> %s" % (proj, proj_dir))
        cfg_file(proj, info["cfg"]["__PROJECT_NAME__"], info["cfg"])
        meta_file(proj, info["title"])
        ctr_file(proj)
        build_notebook(proj)
    print("\ndone")


if __name__ == "__main__":
    main()
