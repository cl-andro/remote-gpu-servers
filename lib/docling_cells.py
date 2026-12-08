"""Granite-Docling-V2 notebook cells (vLLM nightly + HF ``transformers`` engine).

``ibm-granite/granite-docling-v2-2b`` is a 2.68B-parameter vision-language model
that turns a page image into **DocLang** (an XML vocabulary with text, tables,
formulas, code, pictures and layout boxes). It is NOT a llama.cpp GGUF and NOT a
chat model: prompts are ``<doclang>`` plus optional task tags.

The model card's recommended server is vLLM's nightly wheel with the
``transformers`` model implementation (the architecture is brand new, so the
released vLLM does not know it yet):

    pip install -U vllm --pre "transformers==5.23.0" \
        --extra-index-url https://wheels.vllm.ai/nightly
    vllm serve ibm-granite/granite-docling-v2-2b --model-impl transformers ...

Kaggle 2 x T4 (sm_75) notes:
  * 5.4 GB of BF16 weights fit on ONE T4; we keep tensor-parallel at 1 and leave
    the second card free.
  * Turing has no native BF16 arithmetic, so we serve ``--dtype float16`` and
    let vLLM convert the checkpoint (the DocLang output is unaffected).
  * The MTP speculative decoder (3 draft tokens) is enabled by default because
    it is output-identical, but the serve cell falls back to a plain server if
    the nightly wheel rejects ``{"method": "mtp"}``.

Cells:
  1. CELL_DOCLING_SETUP  - install vLLM nightly + transformers 5.23 + docling-core
  2. CELL_DOCLING_SERVE  - start vLLM, publish chat + control tunnels
  3. CELL_DOCLING_KEEPALIVE - heartbeat / clean stop
"""

# Placeholders consumed:
#   __MODEL_REPO__, __MODEL_ALIAS__, __MAX_MODEL_LEN__, __DOCLING_MAX_TOKENS__,
#   __DOCLING_DTYPE__, __DOCLING_MTP__, __DOCLING_GPU__, __HF_TOKEN__,
#   __VLLM_EXTRA_ARGS__, __PORT__, __CTL_PORT__, __SERVE_MINUTES__,
#   plus the shared __PROJECT_NAME__ and cloudflared/auth placeholders.

CELL_DOCLING_SETUP = r'''
# --- Cell 2: install vLLM nightly + transformers for Granite-Docling-V2 -------
import os, subprocess, sys

MODEL_REPO = "__MODEL_REPO__"
MTP = "__DOCLING_MTP__" == "1"

print("--- GPU ---", flush=True)
out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap",
                      "--format=csv,noheader"], capture_output=True, text=True).stdout or ""
print(out or "no nvidia-smi", flush=True)

gpus = []
for line in out.strip().splitlines():
    try:
        name, mem, cap = [x.strip() for x in line.split(",")]
        gpus.append((name, float(mem.replace("MiB", "")) / 1024, cap))
    except Exception:
        pass
if not gpus:
    raise RuntimeError("no NVIDIA GPU visible; Granite-Docling-V2 needs one 16 GB card")

usable = [g for g in gpus if g[1] >= 12]
if not usable:
    raise RuntimeError("Granite-Docling-V2 needs >= 12 GiB VRAM on one card; found %s" % gpus)
print("usable GPUs: %s" % (usable,), flush=True)

# The model architecture (granite_docling) is newer than the released vLLM;
# the model card pins the nightly wheel + transformers 5.23.0.
print("installing vLLM nightly + transformers==5.23.0 ...", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "vllm", "--pre",
                "transformers==5.23.0",
                "--extra-index-url", "https://wheels.vllm.ai/nightly"], check=True)
print("installing docling-core (DocLang -> Markdown/HTML/JSON export) ...", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "docling-core",
                "pillow", "pypdfium2"], check=True)

import vllm, transformers
print("vllm", vllm.__version__, "| transformers", transformers.__version__, flush=True)
print("MTP speculative decoding:", "on" if MTP else "off", flush=True)
'''

CELL_DOCLING_SERVE = r'''
# --- Cell 3: serve Granite-Docling-V2 through vLLM + publish tunnels ---------
import os, re, subprocess, time, urllib.request, json, threading, http.server, sys, shlex

PORT = int("__PORT__")
CTL_PORT = int("__CTL_PORT__")
SERVE_MINUTES = int("__SERVE_MINUTES__")
MODEL_REPO = "__MODEL_REPO__"
MODEL_ALIAS = "__MODEL_ALIAS__"
MAX_MODEL_LEN = int("__MAX_MODEL_LEN__" or "32768")
MAX_TOKENS = int("__DOCLING_MAX_TOKENS__" or "16384")
DTYPE = "__DOCLING_DTYPE__" or "float16"
GPU = "__DOCLING_GPU__" or "0"
MTP = "__DOCLING_MTP__" == "1"
EXTRA_ARGS = shlex.split("__VLLM_EXTRA_ARGS__") if "__VLLM_EXTRA_ARGS__" else []

WORK = "/kaggle/temp/run"
os.makedirs(WORK, exist_ok=True)
STOP_REQUESTED = threading.Event()
LOG_PATH = os.path.join(WORK, "vllm-docling.log")
LOG = open(LOG_PATH, "w")

# Pin the model to one card (16 GiB is plenty for 5.4 GB of weights); the
# second T4 stays free for the notebook / tokenizer.
os.environ["CUDA_VISIBLE_DEVICES"] = GPU
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

HF_TOKEN = "__HF_TOKEN__" or os.environ.get("HF_TOKEN", "")
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN

# ---- cloudflared ----
CF = "/kaggle/temp/cloudflared"
if not os.path.exists(CF):
    cf_urls = [
        "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
        "https://gh-proxy.com/https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
    ]
    ok = False
    for u in cf_urls:
        try:
            subprocess.run(["curl", "-4", "-fSL", "--connect-timeout", "10", "--max-time", "120",
                            "--retry", "2", "--retry-delay", "2", "-o", CF, u], check=True)
            ok = True
            break
        except Exception as e:
            print("cloudflared download failed:", e, flush=True)
    if not ok:
        raise RuntimeError("Failed to download cloudflared from all sources")
os.chmod(CF, 0o755)

def start_tunnel(url, log_path):
    fh = open(log_path, "w")
    subprocess.Popen([CF, "tunnel", "--no-autoupdate", "--url", url],
                     stdout=fh, stderr=subprocess.STDOUT)
    for attempt in range(180):
        time.sleep(2)
        try:
            txt = open(log_path).read()
        except Exception:
            txt = ""
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", txt)
        if m:
            return m.group(0)
        if attempt % 30 == 29:
            print("  ... still waiting for tunnel (%d/180)" % (attempt + 1), flush=True)
    return None

# ---- control server ----
STOP_TOKEN = os.environ.get("CLUSTER_STOP_TOKEN") or os.urandom(8).hex()
class Ctl(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)
    def do_GET(self):
        if self.path.rstrip("/") in ("", "/health"):
            self._send(200, {"ok": True, "stopping": STOP_REQUESTED.is_set(),
                             "model": MODEL_ALIAS})
        elif self.path.startswith("/stop/" + STOP_TOKEN):
            STOP_REQUESTED.set()
            self._send(200, {"ok": True})
        else:
            self._send(404, {"ok": False, "error": "not found"})
    def do_POST(self):
        self.do_GET()

ctl = http.server.ThreadingHTTPServer(("127.0.0.1", CTL_PORT), Ctl)
threading.Thread(target=ctl.serve_forever, daemon=True).start()

# ---- vLLM server ------------------------------------------------------------
COMMON = [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
          "--model", MODEL_REPO,
          "--served-model-name", MODEL_ALIAS,
          "--host", "0.0.0.0", "--port", str(PORT),
          "--dtype", DTYPE,
          "--max-model-len", str(MAX_MODEL_LEN),
          "--max-num-batched-tokens", "8192",
          "--limit-mm-per-prompt", '{"image": 1}',
          "--gpu-memory-utilization", "0.88",
          "--model-impl", "transformers",
          "--trust-remote-code"]

attempts = []
if MTP:
    attempts.append(("mtp", COMMON + ["--speculative-config",
                                      '{"method": "mtp", "num_speculative_tokens": 3}']))
attempts.append(("plain", list(COMMON)))
# Last resort: let vLLM pick its own model implementation.
attempts.append(("native-impl", [a for a in COMMON if a != "--model-impl"
                                 and a != "transformers"]))

def launch(cmd):
    LOG.flush()
    fh = open(LOG_PATH, "w")
    p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
    for i in range(300):                       # up to 25 minutes
        time.sleep(5)
        if p.poll() is not None:
            return None
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=4) as r:
                if r.status == 200:
                    return p
        except Exception:
            pass
        if i % 6 == 0:
            tail = (open(LOG_PATH).read().strip().splitlines() or [""])[-1]
            print("[%ds] loading: %s" % (i * 5, tail[:140]), flush=True)
    return None

server = None
for label, cmd in attempts:
    print("launching (%s): %s" % (label, " ".join(cmd)), flush=True)
    server = launch(cmd)
    if server is not None:
        print("vLLM is UP on port %d (%s)" % (PORT, label), flush=True)
        break
    try:
        server.kill()
    except Exception:
        pass
    print("attempt '%s' failed; log tail:" % label, flush=True)
    print(open(LOG_PATH).read()[-4000:], flush=True)

if server is None:
    print(open(LOG_PATH).read()[-8000:], flush=True)
    raise RuntimeError("vLLM could not load granite-docling-v2 with any fallback")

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
print("Endpoint : %s/v1/chat/completions" % public_url)
print("Health   : %s/health" % public_url)
print("Prompt   : '<doclang>' or '<doclang> [<table>]' etc.")
print("Max out  : %d tokens" % MAX_TOKENS)
print("Stop     : ctr.sh stop")
'''

CELL_DOCLING_KEEPALIVE = r'''
# --- Cell 4: keep the tunnel alive (stop via control tunnel) -----------------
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
