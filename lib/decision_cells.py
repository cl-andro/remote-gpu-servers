"""SenseNova-Decision-4B notebook cells (custom C++ decision server).

`sensenova/SenseNova-Decision-4B` is a 4B multimodal *decision* model: it is
NOT an autoregressive chat model. One forward pass returns structured JSON
under ``answers`` keyed by question ID - choice probabilities, true/false
probability, ordinal score, normalized bounding box, or temporal segment for
text / image / video inputs.

The upstream project (``OpenSenseNova/SenseNova-Decision`` at the pinned
commit) ships:

  * ``sensenova-decision-infer`` - a llama.cpp-derived two-file CLI/worker;
  * ``serve_sensenova_decision.py`` - an HTTP adapter exposing
    ``/health``, ``/v1/models``, ``/docs`` and
    ``POST /v1/decisions`` (alias ``/v1/systemone``, ``/v1/decide``);
  * ``run.sh`` - builds the executable on first launch (we build it in the
    setup cell instead, target ``sensenova-decision-infer`` for sm_75).

The default weight is the official single-file ``model.gguf`` (9.11 GB:
BF16 language backbone + FP16 vision encoder + decision heads). It contains
everything in one file, so the upstream HTTP launcher works unmodified. The
newer split Q8/Q4 quant files need the two-file CLI form and are not used by
the HTTP launcher at this commit.

Cells:
  1. CELL_DECISION_SETUP     - deps, clone+build pinned repo, download GGUF
  2. CELL_DECISION_SERVE     - upstream HTTP server + auth/stop proxy + tunnels
  3. CELL_DECISION_KEEPALIVE - heartbeat / clean stop
"""

# Placeholders consumed:
#   __MODEL_REPO__, __MODEL_FILE__, __MODEL_SIZE_GB__, __MODEL_ALIAS__,
#   __DECISION_REPO__, __DECISION_COMMIT__, __CTX__, __PORT__, __CTL_PORT__,
#   __SERVE_MINUTES__, plus the shared __AUTH_USER__ / __AUTH_PASS__ /
#   __AUTH_KEY__ / __PROJECT_NAME__ placeholders.

CELL_DECISION_SETUP = r'''
# --- Cell 2: build SenseNova-Decision runtime + download GGUF --------------
import os, subprocess, sys, shutil, glob

MODEL_REPO = "__MODEL_REPO__"
MODEL_FILE = "__MODEL_FILE__"
MODEL_SIZE_GB = float("__MODEL_SIZE_GB__")
SRC_REPO = "__DECISION_REPO__"
SRC_COMMIT = "__DECISION_COMMIT__"
SRC_DIR = "/kaggle/temp/SenseNova-Decision"
MODEL_DIR = "/kaggle/temp/models"
os.makedirs(MODEL_DIR, exist_ok=True)

print("--- GPU ---", flush=True)
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap",
                      "--format=csv,noheader"], capture_output=True, text=True).stdout or "no nvidia-smi",
      flush=True)

# ---- system / build deps ---------------------------------------------------
subprocess.run(["apt-get", "update"], check=True, capture_output=True)
subprocess.run(["apt-get", "install", "-y", "git", "curl", "ca-certificates",
                "build-essential", "ffmpeg"], check=True, capture_output=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "cmake>=3.24,<4", "ninja>=1.11,<2"], check=True)

# ---- CUDA toolkit (reuse notebook nvcc, install 12.8 only if missing) -----
nvcc = shutil.which("nvcc")
cuda_home = None
if nvcc:
    cuda_home = os.path.dirname(os.path.dirname(nvcc))
else:
    for cand in ("/usr/local/cuda", "/usr/local/cuda-12.8", "/usr/local/cuda-12.6",
                 "/usr/local/cuda-12.4"):
        if os.path.exists(os.path.join(cand, "bin", "nvcc")):
            cuda_home = cand
            break
if not cuda_home:
    cuda_home = "/usr/local/cuda-12.8"
    subprocess.run([
        "wget", "-q",
        "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb"
    ], check=True)
    subprocess.run(["dpkg", "-i", "cuda-keyring_1.1-1_all.deb"], check=True)
    subprocess.run(["apt-get", "update"], check=True, capture_output=True)
    subprocess.run(["apt-get", "install", "-y", "cuda-toolkit-12-8"], check=True, capture_output=True)
os.environ["CUDA_HOME"] = cuda_home
os.environ["PATH"] = os.path.join(cuda_home, "bin") + ":" + os.environ.get("PATH", "")
os.environ["LD_LIBRARY_PATH"] = os.path.join(cuda_home, "lib64") + ":" + os.environ.get("LD_LIBRARY_PATH", "")
os.environ["CUDACXX"] = os.path.join(cuda_home, "bin", "nvcc")
print(f"CUDA toolkit: {cuda_home}", flush=True)

# ---- clone pinned upstream repo -------------------------------------------
if not os.path.exists(os.path.join(SRC_DIR, "serve_sensenova_decision.py")):
    shutil.rmtree(SRC_DIR, ignore_errors=True)
    os.makedirs(SRC_DIR, exist_ok=True)
    subprocess.run(["git", "init", SRC_DIR], check=True)
    subprocess.run(["git", "-C", SRC_DIR, "remote", "add", "origin",
                    f"https://github.com/{SRC_REPO}.git"], check=True)
    subprocess.run(["git", "-C", SRC_DIR, "fetch", "--depth", "1", "origin", SRC_COMMIT], check=True)
    subprocess.run(["git", "-C", SRC_DIR, "checkout", "FETCH_HEAD"], check=True)
os.chmod(os.path.join(SRC_DIR, "run.sh"), 0o755)
print("SenseNova-Decision source:", SRC_DIR, "commit", SRC_COMMIT, flush=True)

# ---- build sensenova-decision-infer for T4 (sm_75) ------------------------
BUILD_DIR = os.path.join(SRC_DIR, "build", "cuda")
BIN = os.path.join(BUILD_DIR, "bin", "sensenova-decision-infer")
if not os.path.exists(BIN):
    print("Building sensenova-decision-infer (CUDA sm_75) ...", flush=True)
    subprocess.run([
        "cmake", "-S", SRC_DIR, "-B", BUILD_DIR, "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CUDA_ARCHITECTURES=75",
        f"-DCMAKE_CUDA_COMPILER={os.path.join(cuda_home, 'bin', 'nvcc')}",
    ], check=True, env=os.environ.copy())
    subprocess.run([
        "cmake", "--build", BUILD_DIR, "--target", "sensenova-decision-infer",
        "-j", "4",
    ], check=True, env=os.environ.copy())
else:
    print("Reusing existing build:", BIN, flush=True)
print(subprocess.run([BIN, "--help"], capture_output=True, text=True).stdout[:600], flush=True)

# ---- download the single-file GGUF (9.11 GB) ------------------------------
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_FILE)
floor = int(MODEL_SIZE_GB * 1e9 * 0.98)
if not (os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) >= floor):
    url = f"https://huggingface.co/{MODEL_REPO}/resolve/main/{MODEL_FILE}"
    print(f"downloading {MODEL_FILE} -> {MODEL_PATH}", flush=True)
    subprocess.run([
        "curl", "-L", "-C", "-", "--retry", "10", "--retry-delay", "5",
        "--retry-all-errors", "-o", MODEL_PATH, url,
    ], check=True)
actual = os.path.getsize(MODEL_PATH) / 1e9
print(f"model: {MODEL_PATH} ({actual:.2f} GB)", flush=True)
if os.path.getsize(MODEL_PATH) < floor:
    raise RuntimeError(f"model looks truncated: {actual:.2f} GB expected ~{MODEL_SIZE_GB} GB")
'''

CELL_DECISION_SERVE = r'''
# --- Cell 3: serve SenseNova-Decision + publish public tunnels -------------
import os, re, subprocess, time, urllib.request, urllib.error, json
import threading, http.server, base64, sys, glob

PORT = int("__PORT__")
CTL_PORT = int("__CTL_PORT__")
UPSTREAM_PORT = PORT + 2
SERVE_MINUTES = int("__SERVE_MINUTES__")
MODEL_ALIAS = "__MODEL_ALIAS__"
MAX_CTX = int("__CTX__")
SRC_DIR = "/kaggle/temp/SenseNova-Decision"

AUTH_USER = "__AUTH_USER__" or os.environ.get("CLUSTER_AUTH_USER", "")
AUTH_PASS = "__AUTH_PASS__" or os.environ.get("CLUSTER_AUTH_PASS", "")
AUTH_KEY = "__AUTH_KEY__" or os.environ.get("CLUSTER_API_KEY", "")
AUTH_ENABLED = bool((AUTH_USER and AUTH_PASS) or AUTH_KEY)

STOP_REQUESTED = threading.Event()
WORK = "/kaggle/temp/run"
os.makedirs(WORK, exist_ok=True)
LOG_PATH = os.path.join(WORK, "sensenova-decision.log")

# ---- cloudflared (public URLs) ---------------------------------------------
CF = "/kaggle/temp/cloudflared"
if not os.path.exists(CF):
    cf_hits = glob.glob(os.path.join("/kaggle/input", "**", "cloudflared"), recursive=True)
    if cf_hits:
        print(f"Using cloudflared from attached dataset: {cf_hits[0]}", flush=True)
        subprocess.run(["cp", cf_hits[0], CF], check=True)
        os.chmod(CF, 0o755)
    else:
        cf_urls = [
            "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
            "https://gh-proxy.com/https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
        ]
        downloaded = False
        for u in cf_urls:
            try:
                print(f"Downloading cloudflared from {u}...", flush=True)
                subprocess.run(["curl", "-4", "-fSL", "--connect-timeout", "10", "--max-time", "120",
                                "--retry", "2", "--retry-delay", "2", "-o", CF, u], check=True)
                downloaded = True
                break
            except Exception as e:
                print(f"Failed downloading cloudflared from {u}: {e}", flush=True)
        if not downloaded:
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

# ---- upstream SenseNova-Decision HTTP server -------------------------------
env = os.environ.copy()
env["SENSENOVA_DECISION_MODEL"] = MODEL_PATH
env["SENSENOVA_DECISION_MAX_CTX"] = str(MAX_CTX)
server_cmd = [
    sys.executable, os.path.join(SRC_DIR, "serve_sensenova_decision.py"),
    "--host", "127.0.0.1", "--port", str(UPSTREAM_PORT),
    "--model-name", "SenseNova-Decision",
]
print("launching:", " ".join(server_cmd), flush=True)
log_fh = open(LOG_PATH, "w")
server = subprocess.Popen(server_cmd, cwd=SRC_DIR, env=env,
                          stdout=log_fh, stderr=subprocess.STDOUT)

ready = False
for i in range(240):                       # model load + warmup, up to 20 min
    time.sleep(5)
    if server.poll() is not None:
        print("SenseNova-Decision server exited early; log tail:", flush=True)
        print(open(LOG_PATH).read()[-4000:], flush=True)
        raise RuntimeError("SenseNova-Decision server died on startup")
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{UPSTREAM_PORT}/health", timeout=4) as r:
            if r.status == 200:
                ready = True
                break
    except Exception:
        pass
    if i % 6 == 0:
        tail = open(LOG_PATH).read().strip().splitlines()[-1:] or [""]
        print(f"[{i*5}s] loading... {tail[0][:140]}", flush=True)

if not ready:
    print(open(LOG_PATH).read()[-6000:], flush=True)
    raise RuntimeError("SenseNova-Decision server did not become healthy in time (20 min)")

print("SenseNova-Decision upstream is UP on port", UPSTREAM_PORT, flush=True)
print(open(LOG_PATH).read()[-1500:], flush=True)

# ---- authenticating reverse proxy + /stop on the main tunnel --------------
class AuthProxy(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send_json(self, code, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _check_auth(self):
        if not AUTH_ENABLED:
            return True
        path = self.path.split("?")[0].rstrip("/")
        if path in ("/health", "/healthz"):
            return True
        auth = self.headers.get("Authorization", "")
        if auth.startswith("Basic "):
            try:
                creds = base64.b64decode(auth[6:].strip()).decode("utf-8")
                u, p = creds.split(":", 1)
                if u == AUTH_USER and p == AUTH_PASS:
                    return True
            except Exception:
                pass
        elif auth.startswith("Bearer "):
            token = auth[7:].strip()
            if (AUTH_KEY and token == AUTH_KEY) or (AUTH_PASS and token == AUTH_PASS):
                return True
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="AI Cluster Protected"')
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(b'{"error": "Unauthorized: valid username and password required"}\n')
        return False

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS, PUT, DELETE")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_HEAD(self):
        if self._check_auth():
            self._handle("HEAD")

    def do_GET(self):
        if self._check_auth():
            self._handle("GET")

    def do_POST(self):
        if not self._check_auth():
            return
        clean_path = self.path.split("?")[0].rstrip("/")
        if clean_path in ("/stop", "/v1/stop"):
            STOP_REQUESTED.set()
            self._send_json(200, {"ok": True, "message": "shutdown requested"})
            print("STOP_REQUESTED received via main tunnel", flush=True)
            return
        self._handle("POST")

    def _handle(self, method):
        clen = int(self.headers.get("Content-Length", "0") or "0")
        body = self.rfile.read(clen) if clen > 0 else None
        headers = {
            k: v for k, v in self.headers.items()
            if k.lower() not in ("host", "authorization", "content-length",
                                 "connection", "accept-encoding")
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{UPSTREAM_PORT}{self.path}",
            data=body, headers=headers, method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                data = r.read()
                self.send_response(r.status)
                for k, v in r.getheaders():
                    if k.lower() not in ("transfer-encoding", "content-length", "connection"):
                        self.send_header(k, v)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Connection", "close")
                self.end_headers()
                if method != "HEAD":
                    self.wfile.write(data)
        except urllib.error.HTTPError as e:
            data = e.read()
            self.send_response(e.code)
            for k, v in e.headers.items():
                if k.lower() not in ("transfer-encoding", "content-length", "connection"):
                    self.send_header(k, v)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Connection", "close")
            self.end_headers()
            if method != "HEAD":
                self.wfile.write(data)
        except Exception as e:
            self._send_json(502, {"detail": str(e)})
        finally:
            self.close_connection = True

proxy = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), AuthProxy)
threading.Thread(target=proxy.serve_forever, daemon=True).start()
print(f"Proxy listening on port {PORT} (auth={'on' if AUTH_ENABLED else 'off'})", flush=True)

# ---- local control server (stop tunnel) -----------------------------------
STOP_TOKEN = os.environ.get("CLUSTER_STOP_TOKEN") or os.urandom(8).hex()

class Ctl(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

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
            self._send(200, {"ok": True, "message": "shutdown requested"})
            print("STOP_REQUESTED received via control tunnel", flush=True)
        else:
            self._send(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        self.do_GET()

ctl = http.server.ThreadingHTTPServer(("127.0.0.1", CTL_PORT), Ctl)
threading.Thread(target=ctl.serve_forever, daemon=True).start()

# ---- publish both tunnels --------------------------------------------------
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
print("Decisions: %s/v1/decisions" % public_url)
print("Health   : %s/health" % public_url)
print("Docs     : %s/docs" % public_url)
print("Stop     : ctr.sh stop")
'''

CELL_DECISION_KEEPALIVE = r'''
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

try:
    server.terminate()
except Exception:
    pass
print("SERVE_WINDOW_COMPLETE", flush=True)
'''
