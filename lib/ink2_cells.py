"""Inkling 2 Mini notebook cells for the Scream-P100 ``ink2`` engine.

Upstream llama.cpp can load Inkling 2 Mini (``inkling2_loop``) but decodes at
~13 tok/s on two Tesla-class cards. The Scream-P100 project ships a bespoke
CUDA engine (``engine-inkling2/``) written from scratch for the looped MoE that
keeps the whole model in VRAM and reaches ~90-100 tok/s writing on two 16 GB
cards. It is not a Strata fork and not llama.cpp: its own kernels, GGUF reader
(NVFP4 / Q8_0 tensor types only), DSpark/DFlash2 drafter path and
OpenAI-compatible server.

These cells reproduce that engine on Kaggle:

1. clone Scream-P100 (pinned to __INK2_REF__),
2. recompile for Kaggle's T4 (sm_75) -- upstream builds for P100 (sm_60)
   which CUDA 13 has dropped and which T4 cannot run,
3. build the CPU llama.cpp pieces the server needs (llama-tokenize + gguf-py)
   and the optional ink2_tok / ink2_vis helpers,
4. download the model the engine was built for: Xylolabs's NVFP4+Q8_0 GGUF
   (Inkling-2-Mini-NVFP4-Lite.gguf), Unsloth's DSpark drafter and the BF16
   vision projector,
5. run the engine + ink2_server.py and publish the standard two Cloudflare
   tunnels (chat + control) so bin/cluster works unchanged.

Caveat: the exact fine-tune GGUFs (Abiray abliterated, ccore 3D-Coder, ...)
are K-quant GGUFs the ink2 reader cannot load; see the project READMEs for how
they map onto this layout. The engine was validated upstream against the
NVFP4-Q8_0 model and the DSpark drafter; DFlash2 is an extension.
"""

# Placeholders consumed by these cells (all must be substituted):
#   __INK2_REF__, __INK2_ARCH__, __INK2_DRAFTER__, __INK2_PICTURES__,
#   __MODEL_REPO__, __MODEL_FILE__, __MODEL_SIZE_GB__,
#   __DRAFT_FILE__, __DRAFT_SIZE_GB__, __MMPROJ_REPO__, __MMPROJ_FILE__,
#   __MMPROJ_SIZE_GB__,
# plus the shared __PROJECT_NAME__/__MODEL_ALIAS__/__CTX__/__PORT__/__CTL_PORT__/
# __SERVE_MINUTES__ and the optional cloudflared/auth placeholders.
CELL_INK2_SETUP = r'''
# --- Cell 2: build ink2 (Scream-P100) for T4 + download the model -------------
import os, subprocess, shutil, sys, glob, time

INK2_REPO = "Megla123/Scream-P100"
INK2_REF  = "__INK2_REF__"
INK2_ARCH = "__INK2_ARCH__"          # sm_75 for Kaggle T4; upstream uses sm_60 (P100)
INK2_DRAFTER = "__INK2_DRAFTER__"    # dspark (validated) | dflash2 | none
INK2_PICTURES = "__INK2_PICTURES__"  # 1 -> also build ink2_vis + download mmproj

SRC = "/kaggle/temp/Scream-P100"
ENG = os.path.join(SRC, "engine-inkling2")
BUILD = os.path.join(ENG, "build")
DATA = "/kaggle/temp/ink2data"


def run(cmd, cwd=None, env=None):
    print("+", " ".join(cmd) if isinstance(cmd, list) else cmd, flush=True)
    return subprocess.run(cmd, cwd=cwd, env=env, check=True)


def best_gxx():
    for c in ("g++-13", "g++-12", "g++-11", "g++"):
        p = shutil.which(c)
        if p:
            return c
    return "g++"


print("--- toolchain ---", flush=True)
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap",
                      "--format=csv,noheader"], capture_output=True, text=True).stdout)
nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
print("nvcc:", nvcc, subprocess.run([nvcc, "--version"], capture_output=True,
                                    text=True).stdout.strip().splitlines()[-1:])
HOST_CXX = best_gxx()
print("host cxx:", HOST_CXX)
run([sys.executable, "-m", "pip", "install", "-q", "cmake", "ninja"])

# ---- 1. clone Scream-P100 (pinned) -----------------------------------------
# IMPORTANT: do NOT create SRC / ENG / BUILD before this check. A bare
# os.makedirs(BUILD) would make os.path.isdir(SRC) true and skip the clone
# entirely (that was the FileNotFoundError: .../engine-inkling2/src bug).
# Guard on the .git dir so a fresh session clones and a resumed one reuses it.
if not os.path.isdir(os.path.join(SRC, ".git")):
    shutil.rmtree(SRC, ignore_errors=True)   # clear a partial build-only dir
    os.makedirs(os.path.dirname(SRC), exist_ok=True)
    run(["git", "clone", "--depth", "1",
         "https://github.com/%s.git" % INK2_REPO, SRC])
    try:
        run(["git", "-C", SRC, "fetch", "--depth", "1", "origin", INK2_REF])
        run(["git", "-C", SRC, "checkout", "FETCH_HEAD"])
    except Exception as e:
        # Fallback: unshallow-fetch the exact commit, then check it out.
        print("shallow pinned checkout failed (%s); trying full fetch" % e, flush=True)
        try:
            run(["git", "-C", SRC, "fetch", "origin", INK2_REF])
            run(["git", "-C", SRC, "checkout", "FETCH_HEAD"])
        except Exception as e2:
            print("pinned checkout failed (%s); keeping clone HEAD" % e2, flush=True)
    print("Scream-P100 at:",
          subprocess.run(["git", "-C", SRC, "rev-parse", "HEAD"],
                         capture_output=True, text=True).stdout.strip(), flush=True)

if not os.path.isfile(os.path.join(ENG, "src", "ink2_v1.cu")):
    raise RuntimeError(
        "Scream-P100 engine sources missing at %s/engine-inkling2/src "
        "(git clone/checkout failed)" % SRC)
os.makedirs(BUILD, exist_ok=True)
os.makedirs(DATA, exist_ok=True)

LLAMA_CPP_COMMIT = "690b87d"
LB = os.path.join(BUILD, "llama.cpp")

# ---- 2. build the CPU llama.cpp pieces the server needs ---------------------
# llama-tokenize + gguf-py (+ libllama/libggml for ink2_tok / ink2_vis).
if not os.path.exists(os.path.join(LB, "CMakeLists.txt")):
    os.makedirs(LB, exist_ok=True)
    run(["bash", "-lc",
         "curl -L https://github.com/ggml-org/llama.cpp/archive/%s.tar.gz | "
         "tar -xz --strip-components=1 -C %s" % (LLAMA_CPP_COMMIT, LB)])
if not os.path.exists(os.path.join(LB, "build", "bin", "llama-tokenize")):
    run(["cmake", "-S", LB, "-B", os.path.join(LB, "build"),
         "-DGGML_CUDA=OFF", "-DLLAMA_CURL=OFF", "-DCMAKE_BUILD_TYPE=Release"],
        cwd=LB)
    run(["cmake", "--build", os.path.join(LB, "build"),
         "--target", "llama-tokenize", "-j", str(max(2, os.cpu_count() or 2))],
        cwd=LB)

# ---- 3. compile ink2_v1 (the 2-card engine) for sm_75 -----------------------
ENGINE_BIN = os.path.join(BUILD, "ink2_v1")
if not os.path.exists(ENGINE_BIN):
    env = dict(os.environ)
    env["PATH"] = os.path.dirname(nvcc) + ":" + env["PATH"]
    run([nvcc, "-O2", "-std=c++17", "-arch=sm_" + str(INK2_ARCH),
         "-ccbin", HOST_CXX, "-o", ENGINE_BIN, "ink2_v1.cu", "gguf_min.cpp",
         "-lcublas"], cwd=os.path.join(ENG, "src"), env=env)
os.chmod(ENGINE_BIN, 0o755)

# ---- 4. optional ink2_tok (tokenizer that stays up) -------------------------
TOK_BIN = os.path.join(BUILD, "ink2_tok")
_lb_bin = os.path.join(LB, "build", "bin")
_lib_hit = any(os.path.exists(os.path.join(_lb_bin, n)) for n in
               ("libllama.so", "libllama.a", "libllama.dylib"))
if _lib_hit:
    try:
        run([HOST_CXX, "-O2", "-std=c++17",
             "-I" + os.path.join(LB, "include"),
             "-I" + os.path.join(LB, "ggml", "include"),
             "-o", TOK_BIN, "ink2_tok.cpp",
             "-L" + os.path.join(LB, "build", "bin"),
             "-lllama", "-lggml", "-lggml-base",
             "-Wl,-rpath," + os.path.join(LB, "build", "bin")],
            cwd=os.path.join(ENG, "src"))
        os.chmod(TOK_BIN, 0o755)
        print("built ink2_tok", flush=True)
    except Exception as e:
        print("ink2_tok skipped:", e, flush=True)

# ---- 5. download model + drafter (+ mmproj) --------------------------------
def get(url, dest, need):
    if os.path.exists(dest) and os.path.getsize(dest) >= need:
        print("cached", dest, flush=True)
        return dest
    print("downloading %s -> %s" % (url, dest), flush=True)
    subprocess.run(["curl", "-L", "-C", "-", "--retry", "10", "--retry-delay", "5",
                    "--progress-bar", "-o", dest, url], check=True)
    if os.path.getsize(dest) < need:
        raise RuntimeError("download looks truncated: %s" % dest)
    return dest

# Engine-native recipe: Xylolabs NVFP4+Q8_0 GGUF (the layout ink2 was built for).
MODEL = get("https://huggingface.co/Xylolabs/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-NVFP4-Lite.gguf",
            os.path.join(DATA, "Inkling-2-Mini-NVFP4-Lite.gguf"),
            int(float("__MODEL_SIZE_GB__") * 1e9 * 0.98))

DRAFT = ""
if INK2_DRAFTER == "dspark":
    DRAFT = get("https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/dspark-Inkling-2-Mini-Q8_0_Old.gguf",
                os.path.join(DATA, "dspark-Inkling-2-Mini-Q8_0.gguf"),
                int(float("__DRAFT_SIZE_GB__") * 1e9 * 0.98))
elif INK2_DRAFTER == "dflash2":
    DRAFT = get("https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/resolve/main/model.safetensors",
                os.path.join(DATA, "dflash2-Inkling-2-Mini.safetensors"),
                int(float("__DRAFT_SIZE_GB__") * 1e9 * 0.98))
    # run.sh turns the checkpoint into the engine's GGUF at first start via
    # tools/dflash2_gguf.py (needs gguf-py). For simplicity this cell uses the
    # DSpark GGUF path; set __INK2_DRAFTER__=dspark for the validated default.
    print("dflash2 needs the external gguf conversion; falling back to no draft", flush=True)
    DRAFT = ""

MMPROJ = ""
if INK2_PICTURES == "1":
    MMPROJ = get("https://huggingface.co/Xylolabs/Inkling-2-Mini-GGUF/resolve/main/mmproj-Inkling-2-Mini-BF16.gguf",
                 os.path.join(DATA, "mmproj-Inkling-2-Mini-BF16.gguf"),
                 int(float("__MMPROJ_SIZE_GB__") * 1e9 * 0.98))

print("engine:", ENGINE_BIN, flush=True)
print("model :", MODEL, flush=True)
print("draft :", DRAFT or "(none)", flush=True)
print("mmproj:", MMPROJ or "(none)", flush=True)
'''
CELL_INK2_SERVE = r'''
# --- Cell 3: start ink2 engine + server + publish the standard two tunnels ---
import os, re, subprocess, time, urllib.request, json, threading, http.server, socket, glob

PORT = int("__PORT__")
CTL_PORT = int("__CTL_PORT__")
CTX = int("__CTX__")
SERVE_MINUTES = int("__SERVE_MINUTES__")
MODEL_ALIAS = "__MODEL_ALIAS__"

SRC = "/kaggle/temp/Scream-P100"
ENG = os.path.join(SRC, "engine-inkling2")
BUILD = os.path.join(ENG, "build")
DATA = "/kaggle/temp/ink2data"
WORK = "/kaggle/temp/run"
os.makedirs(WORK, exist_ok=True)
STOP_REQUESTED = threading.Event()
LOG = open(os.path.join(WORK, "ink2.log"), "w")

ENGINE_BIN = os.path.join(BUILD, "ink2_v1")
MODEL = os.path.join(DATA, "Inkling-2-Mini-NVFP4-Lite.gguf")
DRAFT = os.path.join(DATA, "dspark-Inkling-2-Mini-Q8_0.gguf")
TOK_BIN = os.path.join(BUILD, "ink2_tok")
SOCK = os.path.join(DATA, "ink2.sock")
if not os.path.exists(ENGINE_BIN):
    raise RuntimeError("engine missing: %s (cell 2 ran?)" % ENGINE_BIN)

# ---- cloudflared binary ----
CF = "/kaggle/temp/cloudflared"
if not os.path.exists(CF):
    cf_urls = [
        "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
        "https://gh-proxy.com/https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
    ]
    downloaded = False
    for u in cf_urls:
        try:
            subprocess.run(["curl", "-4", "-fSL", "--connect-timeout", "10", "--max-time", "120",
                            "--retry", "2", "--retry-delay", "2", "-o", CF, u], check=True)
            downloaded = True
            break
        except Exception as e:
            print("cloudflared download failed:", e, flush=True)
    if not downloaded:
        raise RuntimeError("Failed to download cloudflared")
    os.chmod(CF, 0o755)

def start_tunnel(url, log_path):
    fh = open(log_path, "w")
    subprocess.Popen([CF, "tunnel", "--no-autoupdate", "--url", url],
                     stdout=fh, stderr=subprocess.STDOUT)
    # Increase retries and add exponential backoff for transient trycloudflare failures
    for attempt in range(180):
        time.sleep(2)
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open(log_path).read())
        if m:
            return m.group(0)
        if attempt % 30 == 29:
            print(f"  ... still waiting for tunnel ({attempt+1}/180)", flush=True)
    return None

# ---- control server (so ctr.sh stop works) ----
STOP_TOKEN = os.environ.get("CLUSTER_STOP_TOKEN") or os.urandom(8).hex()
class Ctl(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path.rstrip("/") in ("", "/health"):
            self._send(200, {"ok": True, "stopping": STOP_REQUESTED.is_set(),
                             "model": "__MODEL_ALIAS__"})
        elif self.path.startswith("/stop/" + STOP_TOKEN):
            STOP_REQUESTED.set(); self._send(200, {"ok": True})
        else:
            self._send(404, {"ok": False})
    def do_POST(self): self.do_GET()
ctl = http.server.ThreadingHTTPServer(("127.0.0.1", CTL_PORT), Ctl)
threading.Thread(target=ctl.serve_forever, daemon=True).start()

# ---- launch ink2 engine (2-card, whole model in VRAM) -----------------------
senv = dict(os.environ)
lbs = [os.path.join(p, "build", "bin") for p in glob.glob(os.path.join(BUILD, "llama.cpp"))]
for _x in ("/usr/local/cuda/lib64", "/usr/local/cuda/lib"):
    if os.path.isdir(_x):
        lbs.append(_x)
senv["LD_LIBRARY_PATH"] = ":".join(lbs) + ":" + senv.get("LD_LIBRARY_PATH", "")
cmd = [ENGINE_BIN, "--model", MODEL]
if os.path.exists(DRAFT):
    cmd += ["--mtp", DRAFT]
    dvocab = os.path.join(ENG, "data", "draft_vocab_32768.bin")
    if os.path.exists(dvocab):
        cmd += ["--draft-vocab", dvocab]
cmd += ["--serve", SOCK, "--ctx", str(CTX)]
print("launching:", " ".join(cmd), flush=True)
if os.path.exists(SOCK):
    os.remove(SOCK)
server = subprocess.Popen(cmd, stdout=LOG, stderr=subprocess.STDOUT, env=senv)

ready = False
for i in range(120):
    time.sleep(5)
    if server.poll() is not None:
        LOG.flush()
        print(open(os.path.join(WORK, "ink2.log")).read()[-4000:], flush=True)
        raise RuntimeError("ink2 engine exited on startup")
    if os.path.exists(SOCK):
        ready = True
        break
    if i % 6 == 0:
        print("[%ds] engine loading..." % (i * 5), flush=True)
if not ready:
    raise RuntimeError("ink2 engine did not create its socket in time")
print("ink2 engine socket ready:", SOCK, flush=True)

# ---- the OpenAI-compatible server (ink2_server.py) --------------------------
import sys as _sys
tok_bin = os.path.join(BUILD, "llama.cpp", "build", "bin", "llama-tokenize")
spawn = [_sys.executable, os.path.join(ENG, "serve", "ink2_server.py"),
         "--port", str(PORT), "--sock", SOCK, "--ctx", str(CTX),
         "--model", MODEL, "--alias", MODEL_ALIAS,
         "--tokenizer", tok_bin, "--gguf-py", os.path.join(BUILD, "llama.cpp", "gguf-py")]
if os.path.exists(TOK_BIN):
    spawn += ["--tok", TOK_BIN]
print("server:", " ".join(spawn), flush=True)
srv = subprocess.Popen(spawn, stdout=LOG, stderr=subprocess.STDOUT, env=senv)

srv_ready = False
for i in range(60):
    time.sleep(2)
    if srv.poll() is not None:
        print(open(os.path.join(WORK, "ink2.log")).read()[-3000:], flush=True)
        raise RuntimeError("ink2 server exited on startup")
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=4) as r:
            if r.status == 200:
                srv_ready = True
                break
    except Exception:
        pass
if not srv_ready:
    raise RuntimeError("ink2 server did not become healthy")
print("ink2 server is UP on port", PORT, flush=True)

# ---- tunnels ----
public_url = start_tunnel("http://127.0.0.1:%d" % PORT, os.path.join(WORK, "cf.log"))
control_url = start_tunnel("http://127.0.0.1:%d" % CTL_PORT, os.path.join(WORK, "cf-ctl.log"))
if not public_url or not control_url:
    raise RuntimeError("could not obtain tunnel URLs")
with open("/kaggle/working/CONTROL_URL.txt", "w") as f:
    f.write(public_url + "\n")
with open("/kaggle/working/STOP_URL.txt", "w") as f:
    f.write(control_url + "/stop/" + STOP_TOKEN + "\n")
print("=" * 72)
print("CONTROL_URL=" + public_url)
print("STOP_URL=" + control_url + "/stop/" + STOP_TOKEN)
print("MODEL=" + MODEL_ALIAS)
print("=" * 72)
print("Chat endpoint : %s/v1/chat/completions" % public_url)
print("Health        : %s/health" % public_url)
print("Model name    : %s" % MODEL_ALIAS)
print("Stop from PC  : ctr.sh stop")
'''
CELL_INK2_KEEPALIVE = r'''
# --- Cell 4: keep the tunnel alive (stop via control tunnel) -------------
import time, urllib.request, subprocess

PORT = int("__PORT__")
SERVE_MINUTES = int("__SERVE_MINUTES__")
url = open("/kaggle/working/CONTROL_URL.txt").read().strip()
print("serving for ~%d minutes at %s" % (SERVE_MINUTES, url), flush=True)

for minute in range(SERVE_MINUTES):
    for _ in range(12):
        if STOP_REQUESTED.is_set():
            break
        time.sleep(5)
    if STOP_REQUESTED.is_set():
        print("STOP received from control tunnel -> ending session", flush=True)
        break
    st = "?"
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=5) as r:
            st = str(r.status)
    except Exception as e:
        st = "err %s" % e
    if minute % 5 == 0:
        print("[%dm] health=%s CONTROL_URL=%s" % (minute, st, url), flush=True)
        try:
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                                  "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
            print(gpu, flush=True)
        except Exception:
            pass

print("SERVE_WINDOW_COMPLETE", flush=True)
'''
