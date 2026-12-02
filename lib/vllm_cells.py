"""Looped-Qwen3.8-27B notebook cells (vLLM + the looped-qwen plugin).

sliderforthewin/Looped-Qwen3.8-27B is NOT a GGUF / NOT llama.cpp compatible: it
is a ``v3.1`` gated-workspace adapter (240 MB) + calibrated MTP drafter layered
on the frozen ``Qwen/Qwen3.8-27B`` base, served through a vLLM plugin
(``vllm_looped_qwen38``) that registers itself and auto-downloads
``v3.1/ckpt_200.safetensors`` from Hugging Face.

Hardware reality (documented limitation):
  - BF16 27B base needs ~54 GB weights -> the plugin's own docs say 80 GB+ VRAM.
  - FP8 needs ~48 GB (2 x 24 GB). Kaggle's 2 x Tesla T4 is only 32 GB total,
    so this model CANNOT run on the repo's Kaggle T4 target.
The cells below are a correct, runnable recipe for a host with enough VRAM
(48 GB+), fail fast with a clear message on smaller machines, and still publish
the standard two Cloudflare tunnels so ``bin/cluster`` works unchanged when it
does start.
"""

# Placeholders consumed (all substituted):
#   __MODEL_REPO__ (HF base repo, e.g. Qwen/Qwen3.8-27B),
#   __MODEL_ALIAS__, __MAX_MODEL_LEN__, __MIN_VRAM_GB__, __HF_TOKEN__,
#   __VLLM_EXTRA_ARGS__, __PORT__, __CTL_PORT__, __SERVE_MINUTES__,
#   plus the shared __PROJECT_NAME__ and cloudflared/auth placeholders.

CELL_VLLM_SETUP = r'''
# --- Cell 2: install vLLM + the looped-qwen plugin + preflight VRAM ----------
import os, subprocess, sys

MODEL_REPO = "__MODEL_REPO__"
MIN_VRAM_GB = float("__MIN_VRAM_GB__" or "48")

print("--- GPU ---", flush=True)
out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total",
                      "--format=csv,noheader"], capture_output=True, text=True).stdout or ""
print(out or "no nvidia-smi", flush=True)
gb = 0.0
for line in out.strip().splitlines():
    try:
        gb += float(line.rsplit(" ", 1)[-1].replace("MiB", "").strip()) / 1024
    except Exception:
        pass
print("total VRAM: %.1f GiB (need >= %.0f GiB for this base model)" % (gb, MIN_VRAM_GB), flush=True)
if gb < MIN_VRAM_GB:
    print("\n" + "=" * 70, flush=True)
    print("NOT RUNNABLE ON THIS HOST - documented limitation", flush=True)
    print("=" * 70, flush=True)
    print("Looped-Qwen3.8-27B is an MLX/vLLM plugin model (no GGUF). Its base", flush=True)
    print("Qwen3.8-27B needs ~54 GB (BF16) or ~48 GB (FP8/2x24 GB) of VRAM.", flush=True)
    print("Your GPUs have only %.1f GiB total, so vLLM cannot load it here." % gb, flush=True)
    print("Run this project on hardware with 48 GB+ VRAM (e.g. 2 x 24 GB,", flush=True)
    print("H100/A100/5090) instead of Kaggle's 2 x T4.", flush=True)
    print("=" * 70, flush=True)
    raise RuntimeError("Looped-Qwen3.8-27B preflight failed: needs >= %.0f GiB VRAM, this host has %.1f GiB" % (MIN_VRAM_GB, gb))

print("installing vllm ...", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], check=True)
print("installing vllm_looped_qwen38 plugin ...", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "git+https://github.com/jasontitus/loopedqwen.git#subdirectory=vllm_looped_qwen38"],
               check=True)
print("vllm + plugin installed", flush=True)
'''

CELL_VLLM_SERVE = r'''
# --- Cell 3: serve Qwen3.8-27B through vLLM + the plugin + tunnels ----------
import os, re, subprocess, time, urllib.request, json, threading, http.server, sys, shlex

PORT = int("__PORT__")
CTL_PORT = int("__CTL_PORT__")
SERVE_MINUTES = int("__SERVE_MINUTES__")
MODEL_REPO = "__MODEL_REPO__"
MODEL_ALIAS = "__MODEL_ALIAS__"
MAX_MODEL_LEN = int("__MAX_MODEL_LEN__" or "81920")
EXTRA_ARGS = shlex.split("__VLLM_EXTRA_ARGS__") if "__VLLM_EXTRA_ARGS__" else []

WORK = "/kaggle/temp/run"
os.makedirs(WORK, exist_ok=True)
STOP_REQUESTED = threading.Event()
LOG = open(os.path.join(WORK, "vllm.log"), "w")

# HF token (required if Qwen/Qwen3.8-27B is gated for your org).
HF_TOKEN = "__HF_TOKEN__" or os.environ.get("HF_TOKEN", "")
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN

# ---- cloudflared ----
CF = "/kaggle/temp/cloudflared"
if not os.path.exists(CF):
    subprocess.run(["curl", "-4", "-fSL", "--retry", "3", "-o", CF,
                    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"],
                   check=True)
    os.chmod(CF, 0o755)

def start_tunnel(url, log_path):
    fh = open(log_path, "w")
    subprocess.Popen([CF, "tunnel", "--no-autoupdate", "--url", url],
                     stdout=fh, stderr=subprocess.STDOUT)
    for attempt in range(180):
        time.sleep(2)
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open(log_path).read())
        if m:
            return m.group(0)
        if attempt % 30 == 29:
            print(f"  ... still waiting for tunnel ({attempt+1}/180)", flush=True)
    return None

# ---- control server ----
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

# ---- vLLM server ----
cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
       "--model", MODEL_REPO,
       "--dtype", "bfloat16",
       "--max-model-len", str(MAX_MODEL_LEN),
       "--port", str(PORT),
       "--host", "0.0.0.0",
       "--served-model-name", MODEL_ALIAS,
       '--hf-overrides', json.dumps({"architectures": ["LoopedQwen3_5ForCausalLM"]}),
       ]
cmd += EXTRA_ARGS
print("launching:", " ".join(cmd), flush=True)
srv = subprocess.Popen(cmd, stdout=LOG, stderr=subprocess.STDOUT)

ready = False
for i in range(180):
    time.sleep(5)
    if srv.poll() is not None:
        LOG.flush()
        print(open(os.path.join(WORK, "vllm.log")).read()[-4000:], flush=True)
        raise RuntimeError("vllm exited on startup")
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=4) as r:
            if r.status == 200:
                ready = True
                break
    except Exception:
        pass
    if i % 6 == 0:
        print("[%ds] vllm loading the base + adapter..." % (i * 5), flush=True)
if not ready:
    print(open(os.path.join(WORK, "vllm.log")).read()[-4000:], flush=True)
    raise RuntimeError("vllm did not become healthy")
print("vllm is UP on port", PORT, flush=True)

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

CELL_VLLM_KEEPALIVE = r'''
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
