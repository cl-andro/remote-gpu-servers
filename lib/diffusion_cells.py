"""Block-diffusion (DiffusionGemma) notebook cells.

Upstream llama.cpp has no ``diffusion-gemma`` architecture, so these cells build
a llama.cpp fork that does (PR ggml-org/llama.cpp#24427) and serve the resulting
``llama-diffusion-gemma-server`` (an OpenAI-compatible llama-server analogue:
/v1/chat/completions, /v1/completions, /v1/models, /health, /props, /metrics).

Everything heavy (build, model download, inference) happens ON KAGGLE.
Nothing is downloaded to the local machine.
"""

# Placeholders consumed by these cells:
#   __DIFF_REPO__, __DIFF_REF__, __DIFF_COMMIT__, __DIFF_TARGET__, __CUDA_ARCHS__
#   plus the shared __PROJECT_NAME__/__MODEL_*__/__CTX__/__NGL__/__PORT__/...
#   and the optional cloudflared/auth placeholders.

CELL_DIFFUSION_BUILD = r'''
# --- Cell 3: build llama.cpp (diffusion-gemma fork) ---------------------------
import os, subprocess, shutil, sys, glob, time, multiprocessing

DIFF_REPO   = "__DIFF_REPO__"
DIFF_REF    = "__DIFF_REF__"
DIFF_COMMIT = "__DIFF_COMMIT__"
DIFF_TARGET = "__DIFF_TARGET__"
CUDA_ARCHS  = "__CUDA_ARCHS__"

SRC   = "/kaggle/temp/llama-diffusion"
BUILD = os.path.join(SRC, "build")
BIN   = os.path.join(BUILD, "bin", DIFF_TARGET)
JOBS  = min(4, max(2, multiprocessing.cpu_count()))


def run(cmd, env=None, cwd=None):
    printable = cmd if isinstance(cmd, str) else " ".join(cmd)
    print("+", printable, flush=True)
    return subprocess.run(cmd, check=True, env=env, cwd=cwd)


print("--- toolchain ---", flush=True)
print(subprocess.run(["nvidia-smi",
                      "--query-gpu=name,memory.total,compute_cap",
                      "--format=csv,noheader"], capture_output=True, text=True).stdout,
      flush=True)
nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
print("nvcc:", nvcc, subprocess.run([nvcc, "--version"], capture_output=True,
                                    text=True).stdout.strip().splitlines()[-1:], flush=True)
run([sys.executable, "-m", "pip", "install", "-q", "cmake", "ninja"])


def find_server():
    hits = glob.glob(os.path.join(SRC, "**", DIFF_TARGET), recursive=True)
    return hits[0] if hits else None


def cached_runtime_dir(root):
    """Locate a prebuilt server (+ helper libs) attached as a Kaggle dataset."""
    try:
        entries = os.listdir(root)
    except Exception:
        return None
    direct = os.path.join(root, DIFF_TARGET)
    hits = glob.glob(os.path.join(root, "*", DIFF_TARGET)) + \
           glob.glob(os.path.join(root, DIFF_TARGET))
    if not hits:
        hits = glob.glob(os.path.join(root, "**", DIFF_TARGET), recursive=True)
    if not hits:
        return None
    bindir = os.path.dirname(hits[0])
    # A dataset layout may either hold the binary and its libs together, or keep
    # the libs one level up (mirroring a llama.cpp build tree).
    for cand in (bindir, os.path.dirname(bindir)):
        if glob.glob(os.path.join(cand, "libggml*")) or \
           glob.glob(os.path.join(cand, "libllama*")) or \
           glob.glob(os.path.join(cand, "*.so*")):
            return cand
    return bindir


def adopt_cached(cache_root):
    """Copy a prebuilt server out of an attached dataset into the build tree."""
    src_dir = cached_runtime_dir(cache_root)
    if not src_dir:
        return False
    dst_dir = os.path.join(BUILD, "bin")
    os.makedirs(dst_dir, exist_ok=True)
    picked = 0
    for name in sorted(os.listdir(src_dir)):
        p = os.path.join(src_dir, name)
        if os.path.isfile(p) and (name == DIFF_TARGET or name.endswith(".so")
                                  or ".so." in name):
            shutil.copy2(p, os.path.join(dst_dir, name))
            picked += 1
    print(f"adopted cached diffusion runtime from {cache_root} ({picked} files)",
          flush=True)
    return picked > 0


if not find_server():
    # 0. Reuse a prebuilt binary mounted as a Kaggle dataset (saves ~40 min).
    #    Attach it by adding its ref to `dataset_sources` in kernel-metadata.json.
    for _cache_root in ("/kaggle/input", "/kaggle/temp/dgcache"):
        if os.path.isdir(_cache_root):
            try:
                if adopt_cached(_cache_root):
                    break
            except Exception as _e:
                print("cache adoption skipped:", _e, flush=True)

# Only build when the cache did not give us a working server.
if not find_server():
    if not os.path.isfile(os.path.join(SRC, "CMakeLists.txt")):
        cloned = False
        # Preferred: shallow clone of the fork's branch.
        try:
            run(["git", "clone", "--depth", "1", "--branch", DIFF_REF,
                 f"https://github.com/{DIFF_REPO}.git", SRC])
            cloned = os.path.isfile(os.path.join(SRC, "CMakeLists.txt"))
        except Exception as e:
            print("branch clone failed:", e, flush=True)
            shutil.rmtree(SRC, ignore_errors=True)
        # Fallback: blobless clone + exact commit fetch (branch deleted/renamed).
        if not cloned:
            run(["git", "clone", "--filter=blob:none", "--no-checkout",
                 f"https://github.com/{DIFF_REPO}.git", SRC])
            ref = DIFF_COMMIT or DIFF_REF
            run(["git", "-C", SRC, "fetch", "--depth", "1", "origin", ref])
            run(["git", "-C", SRC, "checkout", ref])

    env = dict(os.environ)
    env["PATH"] = os.path.dirname(nvcc) + ":" + env["PATH"]
    env["CUDA_HOME"] = os.path.dirname(os.path.dirname(nvcc))

    # Kaggle dual-T4 (sm75): build only for that arch to keep the compile short.
    # GGML_CUDA_NO_VMM: Kaggle's CUDA 13 toolkit ships no libcuda.so import stub,
    # so CMake cannot create the CUDA::cuda_driver imported target here (build
    # otherwise dies at "Generate step"). Without VMM ggml-cuda uses plain
    # cudaMalloc buffers, which still splits across both T4s fine.
    run(["cmake", "-S", SRC, "-B", BUILD, "-G", "Ninja",
         "-DCMAKE_BUILD_TYPE=Release",
         f"-DCMAKE_CUDA_ARCHITECTURES={CUDA_ARCHS}",
         f"-DCMAKE_CUDA_COMPILER={nvcc}",
         "-DGGML_CUDA=ON",
         "-DGGML_CUDA_NO_VMM=ON",
         "-DGGML_OPENMP=OFF",
         "-DGGML_CCACHE=OFF",
         "-DLLAMA_CURL=OFF",
         "-DLLAMA_BUILD_UI=OFF",
         "-DLLAMA_BUILD_TESTS=OFF",
         "-DLLAMA_BUILD_EXAMPLES=ON",
         "-DLLAMA_BUILD_TOOLS=ON"], env=env)

    run(["cmake", "--build", BUILD, "--target", DIFF_TARGET,
         "-j", str(JOBS)], env=env)
    # CLI twin (used for offline smoke tests / debugging)
    cli_target = DIFF_TARGET.replace("-server", "-cli")
    try:
        run(["cmake", "--build", BUILD, "--target", cli_target,
             "-j", str(JOBS)], env=env)
    except Exception as e:
        print("optional "+cli_target+" build skipped:", e, flush=True)

SERVER_BIN = find_server()
if not SERVER_BIN:
    raise RuntimeError("llama-diffusion-gemma-server was not produced by the build")
os.chmod(SERVER_BIN, 0o755)
BIN_DIR = os.path.dirname(SERVER_BIN)

# Publish the freshly built runtime under /kaggle/working so it can be grabbed
# once with `kaggle kernels output` and turned into a Kaggle dataset. Every
# later session then skips the compile entirely (see adopt_cached above).
PUBLISH = "/kaggle/working/diffusion-gemma-server"
try:
    os.makedirs(PUBLISH, exist_ok=True)
    picked = 0
    for name in sorted(os.listdir(BIN_DIR)):
        p = os.path.join(BIN_DIR, name)
        if os.path.isfile(p) and (name == DIFF_TARGET or name.endswith(".so")
                                  or ".so." in name):
            shutil.copy2(p, os.path.join(PUBLISH, name))
            picked += 1
    total = sum(os.path.getsize(os.path.join(PUBLISH, f)) for f in os.listdir(PUBLISH)) / 1e6
    print(f"published {picked} build artefacts ({total:.0f} MB) to {PUBLISH}", flush=True)
except Exception as e:
    print("publishing build artefacts skipped:", e, flush=True)

# Symlink every shared library the binary needs next to it.
for so_file in glob.glob(os.path.join(BUILD, "**", "*.so*"), recursive=True):
    dest = os.path.join(BIN_DIR, os.path.basename(so_file))
    if not os.path.exists(dest):
        try:
            os.symlink(so_file, dest)
        except Exception:
            try:
                shutil.copy2(so_file, dest)
            except Exception:
                pass

lib_dirs = {os.path.dirname(p) for p in glob.glob(os.path.join(BUILD, "**", "*.so*"), recursive=True)}
lib_dirs.add(BIN_DIR)
for extra in ("/usr/local/cuda/lib64", "/usr/local/cuda/lib"):
    if os.path.isdir(extra):
        lib_dirs.add(extra)
DIFF_LIB_PATH = ":".join(sorted(lib_dirs))

print("diffusion server:", SERVER_BIN, flush=True)
print(subprocess.run([SERVER_BIN, "--version"], capture_output=True, text=True).stdout or
      subprocess.run([SERVER_BIN, "--help"], capture_output=True, text=True).stdout[:400],
      flush=True)
print("LD_LIBRARY_PATH:", DIFF_LIB_PATH, flush=True)
'''

CELL_DIFFUSION_SERVE = r'''
# --- Cell 4: start llama-diffusion-gemma-server + publish public tunnels ------
import os, re, subprocess, time, urllib.request, json, threading, http.server, socket
import glob, base64

PORT = int("__PORT__")
CTL_PORT = int("__CTL_PORT__")
CTX = int("__CTX__")
NGL = int("__NGL__")
SPLIT_MODE = "__SPLIT_MODE__"
EXTRA_ARGS = "__EXTRA_ARGS__".split()
DIFF_STEPS = int("__DIFF_STEPS__" or "48")
FLASH_ATTN = "__FLASH_ATTN__" or "off"
MODEL_REPO = "__MODEL_REPO__"
MODEL_FILE = "__MODEL_FILE__"
MODEL_ALIAS = "__MODEL_ALIAS__"
DIFF_TARGET = "__DIFF_TARGET__"

# Set by the control server's /stop route; cell 5 watches it and exits cleanly.
STOP_REQUESTED = threading.Event()

WORK = "/kaggle/temp/run"
os.makedirs(WORK, exist_ok=True)
LLM_LOG = os.path.join(WORK, "diffusion-server.log")
CF_LOG = os.path.join(WORK, "cloudflared.log")
CTL_LOG = os.path.join(WORK, "cloudflared-ctl.log")
MODEL_PATH = os.path.join("/kaggle/temp/models", MODEL_FILE)

if not os.path.exists(MODEL_PATH):
    raise RuntimeError(f"model file missing: {MODEL_PATH} (cell 2 should have downloaded it)")

# ---- cloudflared (public URL) ----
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
                                "--retry", "2", "--retry-delay", "2",
                                "-o", CF, u], check=True)
                downloaded = True
                break
            except Exception as e:
                print(f"Failed downloading cloudflared from {u}: {e}", flush=True)
        if not downloaded:
            raise RuntimeError("Failed to download cloudflared from all sources")
        os.chmod(CF, 0o755)

AUTH_USER = "__AUTH_USER__" or os.environ.get("CLUSTER_AUTH_USER", "")
AUTH_PASS = "__AUTH_PASS__" or os.environ.get("CLUSTER_AUTH_PASS", "")
AUTH_KEY = "__AUTH_KEY__" or os.environ.get("CLUSTER_API_KEY", "")
AUTH_ENABLED = bool((AUTH_USER and AUTH_PASS) or AUTH_KEY)
LLAMA_TARGET_PORT = PORT if not AUTH_ENABLED else (PORT + 2)

# ---- block-diffusion server (OpenAI-compatible) ----
SERVER_BIN = (glob.glob(os.path.join("/kaggle/temp/llama-diffusion", "**", DIFF_TARGET),
                        recursive=True) or [""])[0]
if not SERVER_BIN or not os.path.exists(SERVER_BIN):
    raise RuntimeError("llama-diffusion-gemma-server not found (did cell 3 fail?)")
DIFF_BIN_DIR = os.path.dirname(SERVER_BIN)

# Block-diffusion uses a fixed 256-token canvas; the context just needs room for
# prompt + a few canvases. P2P disabled: no NVLink on Kaggle dual-T4.
# NOTE: no --jinja here. The fork registers it only for
# {SERVER, COMPLETION, CLI, MTMD}, and this binary parses with
# LLAMA_EXAMPLE_DIFFUSION, so it would abort with "invalid argument".
# It does not need it: common_chat_templates_init() reads the GGUF's own chat
# template and renders it with Minja regardless.
env = os.environ.copy()
env.pop("GGML_CUDA_P2P", None)
env["NCCL_P2P_DISABLE"] = "1"
env["GGML_CUDA_DISABLE_GRAPHS"] = "1"

cmd = [SERVER_BIN, "-m", MODEL_PATH, "-ngl", str(NGL),
       "-c", str(CTX), "--host", "127.0.0.1", "--port", str(LLAMA_TARGET_PORT),
       "--diffusion-steps", str(DIFF_STEPS), "--metrics", "--slots"]

if SPLIT_MODE == "none":
    cmd += ["--split-mode", "none", "--main-gpu", "0"]
    env["CUDA_VISIBLE_DEVICES"] = "0"
elif SPLIT_MODE:
    cmd += ["--split-mode", SPLIT_MODE]
    if "--tensor-split" not in EXTRA_ARGS and "-ts" not in EXTRA_ARGS:
        cmd += ["--tensor-split", "1,1"]

# The block-diffusion server ignores the request "model" field and answers with
# its own id (the GGUF stem), so no --alias flag is needed here.

if "-fa" in EXTRA_ARGS or "--flash-attn" in EXTRA_ARGS or FLASH_ATTN == "on":
    cmd += ["-fa", "on"]
cmd += EXTRA_ARGS

lib_dirs = {os.path.dirname(p) for p in glob.glob(
    os.path.join("/kaggle/temp/llama-diffusion", "**", "*.so*"), recursive=True)}
lib_dirs.add(DIFF_BIN_DIR)
for extra in ("/usr/local/cuda/lib64", "/usr/local/cuda/lib"):
    if os.path.isdir(extra):
        lib_dirs.add(extra)
env["LD_LIBRARY_PATH"] = ":".join(sorted(lib_dirs)) + ":" + env.get("LD_LIBRARY_PATH", "")

print("launching:", " ".join(cmd), flush=True)
llm_log_fh = open(LLM_LOG, "w")
server = subprocess.Popen(cmd, stdout=llm_log_fh, stderr=subprocess.STDOUT,
                          env=env, cwd=DIFF_BIN_DIR)

# ---- wait for readiness ----
ready = False
for i in range(360):                      # up to 30 minutes (fork build + load)
    time.sleep(5)
    if server.poll() is not None:
        print("diffusion-server exited early; log tail:", flush=True)
        print(open(LLM_LOG).read()[-4000:], flush=True)
        raise RuntimeError("diffusion-server died on startup")
    for health in ("/health", "/v1/health"):
        try:
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{LLAMA_TARGET_PORT}{health}", timeout=4) as r:
                if r.status == 200:
                    ready = True
                    break
        except Exception:
            pass
    if ready:
        break
    if i % 6 == 0:
        tail = open(LLM_LOG).read().strip().splitlines()[-1:] or [""]
        print(f"[{i*5}s] loading... {tail[0][:120]}", flush=True)

if not ready:
    print(open(LLM_LOG).read()[-4000:], flush=True)
    raise RuntimeError("diffusion-server did not become healthy in time")

print("diffusion-server is UP on port", LLAMA_TARGET_PORT, flush=True)
try:
    with urllib.request.urlopen(f"http://127.0.0.1:{LLAMA_TARGET_PORT}/props", timeout=10) as r:
        print("props:", r.read().decode()[:600], flush=True)
except Exception:
    pass

print("\n--- GPU & DIFFUSION-SERVER STARTUP REPORT ---", flush=True)
try:
    for l in open(LLM_LOG).read().splitlines():
        if any(k in l.lower() for k in ("cuda", "device", "offload", "layer", "vram",
                                        "buffer", "tensor_split", "canvas", "denoise")):
            print("  " + l, flush=True)
except Exception as e:
    print(f"Failed reading LLM_LOG summary: {e}", flush=True)

print("--- INITIAL NVIDIA-SMI VRAM USAGE ---", flush=True)
print(subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                     "--format=csv"], capture_output=True, text=True).stdout or "no nvidia-smi",
      flush=True)

# ---- authenticating reverse proxy (if auth enabled) ----
if AUTH_ENABLED:
    class AuthProxy(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def _check_auth(self):
            path = self.path.split("?")[0].rstrip("/")
            if path in ("/health", "/healthz"):
                return True
            auth = self.headers.get("Authorization", "")
            if auth.startswith("Basic "):
                try:
                    u, p = base64.b64decode(auth[6:].strip()).decode("utf-8").split(":", 1)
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
            self.end_headers()

        def do_HEAD(self):
            if self._check_auth(): self._forward("HEAD")
        def do_GET(self):
            if not self._check_auth(): return
            clean_path = self.path.split("?")[0].rstrip("/")
            if clean_path in ("/log", "/v1/log"):
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                try:
                    with open(LLM_LOG, "rb") as f:
                        f.seek(max(0, os.path.getsize(LLM_LOG) - 100000))
                        self.wfile.write(f.read())
                except Exception as e:
                    self.wfile.write(f"Error reading log: {e}\n".encode())
                return
            self._forward("GET")
        def do_POST(self):
            if not self._check_auth(): return
            clean_path = self.path.split("?")[0].rstrip("/")
            if clean_path in ("/stop", "/v1/stop"):
                STOP_REQUESTED.set()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"ok": true, "message": "shutdown requested"}\n')
                print("STOP_REQUESTED received via auth tunnel", flush=True)
                return
            self._forward("POST")

        def _forward(self, method):
            content_len = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_len) if content_len > 0 else None
            headers = {k: v for k, v in self.headers.items()
                       if k.lower() not in ("host", "authorization", "content-length")}
            is_stream = False
            if body and method == "POST":
                try:
                    is_stream = bool(json.loads(body.decode("utf-8")).get("stream", False))
                except Exception:
                    is_stream = False

            if not is_stream:
                req = urllib.request.Request(f"http://127.0.0.1:{LLAMA_TARGET_PORT}{self.path}",
                                             data=body, headers=headers, method=method)
                try:
                    with urllib.request.urlopen(req, timeout=1200) as r:
                        self.send_response(r.status)
                        for k, v in r.getheaders():
                            if k.lower() not in ("transfer-encoding", "content-length", "connection"):
                                self.send_header(k, v)
                        self.send_header("Connection", "close")
                        self.end_headers()
                        while True:
                            chunk = r.read1(4096) if hasattr(r, "read1") else r.read(4096)
                            if not chunk: break
                            self.wfile.write(chunk); self.wfile.flush()
                except urllib.error.HTTPError as e:
                    self.send_response(e.code)
                    for k, v in e.headers.items():
                        if k.lower() not in ("transfer-encoding", "content-length", "connection"):
                            self.send_header(k, v)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(e.read())
                except (BrokenPipeError, ConnectionResetError):
                    pass
                except Exception as e:
                    self.send_response(502)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(json.dumps({"error": str(e)}).encode())
                finally:
                    self.close_connection = True
                    try: self.connection.shutdown(socket.SHUT_WR)
                    except Exception: pass
                return

            # Streaming request: send SSE headers immediately (Cloudflare 100s timeout)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.flush()

            fetch_res = [None, None]
            fetch_done = threading.Event()

            def _fetch_stream():
                try:
                    req = urllib.request.Request(f"http://127.0.0.1:{LLAMA_TARGET_PORT}{self.path}",
                                                 data=body, headers=headers, method=method)
                    fetch_res[0] = urllib.request.urlopen(req, timeout=1800)
                except Exception as ex:
                    fetch_res[1] = ex
                finally:
                    fetch_done.set()

            threading.Thread(target=_fetch_stream, daemon=True).start()

            sent = 0
            while (not fetch_done.is_set()) or (fetch_res[0] is not None):
                if fetch_done.wait(timeout=15):
                    if fetch_res[0] is None:
                        break
                    try:
                        while True:
                            chunk = fetch_res[0].read1(4096)
                            if not chunk: break
                            self.wfile.write(chunk); self.wfile.flush()
                            sent += len(chunk)
                    except Exception:
                        pass
                    break
                try:
                    self.wfile.write(b": ping\n\n"); self.wfile.flush()
                except Exception:
                    break

    proxy = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), AuthProxy)
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    print("auth proxy listening on port", PORT, flush=True)

# ---- publish both tunnels ----
CF_TOKEN = "__CLOUDFLARE_TUNNEL_TOKEN__" or os.environ.get("CLOUDFLARE_TUNNEL_TOKEN", "")
STATIC_URL = "__STATIC_URL__" or os.environ.get("CLUSTER_URL", "")
# Use unique quick tunnel per model (allows multiple models simultaneously)
# Set USE_NAMED_TUNNEL=1 in env to force static URL (single model only)
USE_NAMED_TUNNEL = os.environ.get("USE_NAMED_TUNNEL", "0") == "1"


def start_public_tunnel(url, log_path):
    fh = open(log_path, "w")
    if CF_TOKEN and USE_NAMED_TUNNEL:
        print("Starting named Cloudflare tunnel with token...", flush=True)
        proc = subprocess.Popen([CF, "tunnel", "--no-autoupdate", "run", "--token", CF_TOKEN,
                                "--url", url], stdout=fh, stderr=subprocess.STDOUT)
        time.sleep(5)
        if proc.poll() is not None:
            fh.flush()
            print("cloudflared failed to start! Log tail:", flush=True)
            print(open(log_path).read()[-2000:], flush=True)
            raise RuntimeError("named cloudflared tunnel exited immediately")
        return STATIC_URL or "https://ai.883742.xyz"
    else:
        subprocess.Popen([CF, "tunnel", "--no-autoupdate", "--url", url],
                         stdout=fh, stderr=subprocess.STDOUT)
        for _ in range(60):
            time.sleep(2)
            m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open(log_path).read())
            if m:
                return m.group(0)
        return None


def start_tunnel(url, log_path):
    fh = open(log_path, "w")
    subprocess.Popen([CF, "tunnel", "--no-autoupdate", "--url", url],
                     stdout=fh, stderr=subprocess.STDOUT)
    for _ in range(60):
        time.sleep(2)
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open(log_path).read())
        if m:
            return m.group(0)
    return None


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
            self._send(200, {"ok": True, "stopping": STOP_REQUESTED.is_set()})
        elif self.path.startswith("/stop/" + STOP_TOKEN):
            STOP_REQUESTED.set()
            self._send(200, {"ok": True, "message": "shutdown requested"})
            print("STOP_REQUESTED received via control tunnel", flush=True)
        else:
            self._send(404, {"error": "not found"})


ctl_server = http.server.ThreadingHTTPServer(("127.0.0.1", CTL_PORT), Ctl)
threading.Thread(target=ctl_server.serve_forever, daemon=True).start()

public_url = start_public_tunnel(f"http://127.0.0.1:{PORT}", CF_LOG)
control_url = start_tunnel(f"http://127.0.0.1:{CTL_PORT}", CTL_LOG)

if not public_url:
    print("cloudflared log:", open(CF_LOG).read()[-2000:], flush=True)
    raise RuntimeError("could not obtain a public tunnel URL")
if not control_url:
    print("control cloudflared log:", open(CTL_LOG).read()[-2000:], flush=True)
    raise RuntimeError("could not obtain a control tunnel URL")

with open("/kaggle/working/CONTROL_URL.txt", "w") as f:
    f.write(public_url + "\n")
with open("/kaggle/working/STOP_URL.txt", "w") as f:
    f.write(control_url + "/stop/" + STOP_TOKEN + "\n")

print("=" * 72)
print("CONTROL_URL=" + public_url)
print("STOP_URL=" + control_url + "/stop/" + STOP_TOKEN)
print("MODEL=" + MODEL_REPO)
print("=" * 72)
print(f"Web UI         : {public_url}")
print(f"Chat API       : {public_url}/v1/chat/completions")
print(f"Health         : {public_url}/health")
print("Stop from PC   : ctr.sh stop   (uses the control tunnel above)")
'''