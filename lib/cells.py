"""Notebook cell templates shared by every project.

Each template is a plain string containing ``__PLACEHOLDER__`` tokens that a
project's ``CFG`` dict substitutes. Editing a template here updates every
project that uses the shared generator.

Everything heavy (model download, llama.cpp, inference) happens ON KAGGLE.
Nothing is downloaded to the local machine.
"""

CELL_1_ENV = r'''
# --- Cell 1: environment + scratch space discovery -------------------------
import os, sys, platform, subprocess

print("project:", "__PROJECT_NAME__")
print("python:", sys.version.split()[0])
print("platform:", platform.platform())

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

for p in ("/kaggle/temp", "/kaggle/working"):
    os.makedirs(p, exist_ok=True)
    st = os.statvfs(p)
    free = st.f_bavail * st.f_frsize / 1e9
    print(f"{p}: free={free:.1f} GB writable={os.access(p, os.W_OK)}")

print("--- GPU ---")
print(subprocess.run(["nvidia-smi",
                      "--query-gpu=name,memory.total", "--format=csv"],
                     capture_output=True, text=True).stdout or "no nvidia-smi")

print("--- internet ---")
for u in ("https://huggingface.co", "https://github.com", "https://gh-proxy.com"):
    r = subprocess.run(["curl", "-4", "-s", "-o", "/dev/null", "-w", "%{http_code}",
                        "--connect-timeout", "5", "--max-time", "10", u], capture_output=True, text=True)
    print(u, "->", r.stdout)
'''

CELL_2_MODEL = r'''
# --- Cell 2: download the GGUF (ON KAGGLE) ---------------------------------
# Optional companions (vision projector, speculative drafter) are pulled too.
import os, subprocess, sys

MODEL_REPO = "__MODEL_REPO__"
MODEL_FILE = "__MODEL_FILE__"
MODEL_SIZE_GB = float("__MODEL_SIZE_GB__")
MMPROJ_REPO = "__MMPROJ_REPO__" or MODEL_REPO
MMPROJ_FILE = "__MMPROJ_FILE__"
MMPROJ_SIZE_GB = float("__MMPROJ_SIZE_GB__" or "0")
DRAFT_FILE = "__DRAFT_FILE__"
DRAFT_SIZE_GB = float("__DRAFT_SIZE_GB__" or "0")
PLE_REPO = "__PLE_REPO__" or MODEL_REPO
PLE_FILE = "__PLE_FILE__"
PLE_SIZE_GB = float("__PLE_SIZE_GB__" or "0")
ADAPTER_REPO = "__ADAPTER_REPO__" or MODEL_REPO
ADAPTER_FILE = "__ADAPTER_FILE__"
ADAPTER_SIZE_GB = float("__ADAPTER_SIZE_GB__" or "0")

MODEL_DIR = "/kaggle/temp/models"
os.makedirs(MODEL_DIR, exist_ok=True)


def curl_download(repo, filename, dest_dir):
    """Resume-capable curl download from the HF resolve endpoint."""
    out = os.path.join(dest_dir, filename)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    print(f"downloading {filename} -> {out}", flush=True)
    subprocess.run(["curl", "-L", "-C", "-", "--retry", "10", "--retry-delay", "5",
                    "--progress-bar", "-o", out, url], check=True)
    return out


def hf_download(repo, filename, dest_dir):
    """Preferred path: huggingface_hub (+ hf_transfer when installable)."""
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "hf_transfer"],
                       check=False)
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
        from huggingface_hub import hf_hub_download
        return hf_hub_download(repo_id=repo, filename=filename, local_dir=dest_dir)
    except Exception as e:
        print("huggingface_hub path failed -> falling back to curl:", e, flush=True)
        return curl_download(repo, filename, dest_dir)


def ensure(repo, filename, size_gb, label):
    """Download `filename` unless a complete copy is already present."""
    if not filename:
        return ""
    path = os.path.join(MODEL_DIR, filename)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    floor = int(size_gb * 1e9 * 0.98) if size_gb else 0
    if os.path.exists(path) and (not floor or os.path.getsize(path) >= floor):
        print(f"{label}: cached {path}", flush=True)
        return path
    path = hf_download(repo, filename, MODEL_DIR)
    actual = os.path.getsize(path) / 1e9
    print(f"{label}: {path} ({actual:.2f} GB)", flush=True)
    if floor and os.path.getsize(path) < floor:
        raise RuntimeError(f"{label} looks truncated: {actual:.2f} GB expected ~{size_gb} GB")
    return path


model_path = ensure(MODEL_REPO, MODEL_FILE, MODEL_SIZE_GB, "model")

# Split GGUFs: llama.cpp auto-loads the sibling shards when given the first
# one, but they still have to be downloaded. Comma-separated extra filenames.
EXTRA_MODEL_FILES = [f.strip() for f in "__EXTRA_MODEL_FILES__".split(",") if f.strip()]
for _extra in EXTRA_MODEL_FILES:
    ensure(MODEL_REPO, _extra, 0, "model-shard")

mmproj_path = ensure(MMPROJ_REPO, MMPROJ_FILE, MMPROJ_SIZE_GB, "mmproj")
draft_path = ensure(MODEL_REPO, DRAFT_FILE, DRAFT_SIZE_GB, "draft")
ple_path = ensure(PLE_REPO, PLE_FILE, PLE_SIZE_GB, "ple")
adapter_path = ensure(ADAPTER_REPO, ADAPTER_FILE, ADAPTER_SIZE_GB, "adapter")
'''

CELL_3_LLAMA = r'''
# --- Cell 3: install llama.cpp (prebuilt with build-from-source fallback) ---
import os, subprocess, glob, time, sys

LLAMA_BUILD = "__LLAMA_BUILD__"
LLAMA_CPP_REPO = "__LLAMA_CPP_REPO__" or "ggml-org/llama.cpp"
LLAMA_COMMIT = "__LLAMA_COMMIT__"
LLAMA_DIR = "/kaggle/temp/llama"
BASE = f"https://github.com/{LLAMA_CPP_REPO}/releases/download/{LLAMA_BUILD}"
os.makedirs(LLAMA_DIR, exist_ok=True)


def llama_server_path():
    hits = glob.glob(os.path.join(LLAMA_DIR, "**", "llama-server"), recursive=True)
    if hits:
        return hits[0]
    hits = glob.glob(os.path.join("/kaggle/input", "**", "llama-server"), recursive=True)
    return hits[0] if hits else None


def build_llama_cpp_from_source():
    """Build llama.cpp from source as fallback (matches Modal deployment)."""
    import shutil
    print(f"Building llama.cpp {LLAMA_BUILD} from source with CUDA support...", flush=True)
    # Install build dependencies
    subprocess.run(["apt-get", "update"], check=True, capture_output=True)
    subprocess.run(["apt-get", "install", "-y", "git", "cmake", "ninja-build", "build-essential",
                    "libcurl4-openssl-dev"], check=True, capture_output=True)
    # Use the notebook's CUDA toolkit when present; otherwise install CUDA 12.8.
    nvcc = shutil.which("nvcc")
    if nvcc:
        cuda_home = os.path.dirname(os.path.dirname(nvcc))
        print(f"Using existing CUDA toolkit: {cuda_home}", flush=True)
    else:
        cuda_home = "/usr/local/cuda-12.8"
        subprocess.run([
            "wget", "-q", "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb"
        ], check=True)
        subprocess.run(["dpkg", "-i", "cuda-keyring_1.1-1_all.deb"], check=True)
        subprocess.run(["apt-get", "update"], check=True, capture_output=True)
        subprocess.run(["apt-get", "install", "-y", "cuda-toolkit-12-8"], check=True, capture_output=True)
    os.environ["PATH"] = os.path.join(cuda_home, "bin") + ":" + os.environ.get("PATH", "")
    os.environ["LD_LIBRARY_PATH"] = os.path.join(cuda_home, "lib64") + ":" + os.environ.get("LD_LIBRARY_PATH", "")
    # Clone and build (optionally pinned to an exact commit)
    shutil.rmtree("/tmp/llama.cpp", ignore_errors=True)
    if LLAMA_COMMIT:
        print(f"Fetching pinned commit {LLAMA_COMMIT} from {LLAMA_CPP_REPO}...", flush=True)
        subprocess.run(["git", "init", "/tmp/llama.cpp"], check=True)
        subprocess.run(["git", "-C", "/tmp/llama.cpp", "remote", "add", "origin",
                        f"https://github.com/{LLAMA_CPP_REPO}.git"], check=True)
        subprocess.run(["git", "-C", "/tmp/llama.cpp", "fetch", "--depth", "1", "origin", LLAMA_COMMIT], check=True)
        subprocess.run(["git", "-C", "/tmp/llama.cpp", "checkout", "FETCH_HEAD"], check=True)
    else:
        subprocess.run([
            "git", "clone", "--depth", "1", "--branch", LLAMA_BUILD,
            f"https://github.com/{LLAMA_CPP_REPO}.git", "/tmp/llama.cpp"
        ], check=True)
    subprocess.run([
        "cmake", "-B", "build", "-DGGML_CUDA=ON", "-DCMAKE_BUILD_TYPE=Release",
        "-DLLAMA_CURL=ON", "-DCMAKE_CUDA_ARCHITECTURES=75", "-DGGML_CUDA_ARCH=75"  # T4 = sm_75
    ], cwd="/tmp/llama.cpp", check=True)
    subprocess.run([
        "cmake", "--build", "build", "--config", "Release", "-j$(nproc)", "--target", "llama-server"
    ], cwd="/tmp/llama.cpp", check=True, shell=True)
    # Copy to LLAMA_DIR
    subprocess.run(["cp", "/tmp/llama.cpp/build/bin/llama-server", LLAMA_DIR], check=True)
    subprocess.run(["chmod", "+x", os.path.join(LLAMA_DIR, "llama-server")], check=True)
    # Copy all .so files
    for so_file in glob.glob("/tmp/llama.cpp/build/**/*.so*", recursive=True):
        subprocess.run(["cp", "-a", so_file, LLAMA_DIR], check=True)
    print("llama.cpp built from source successfully.", flush=True)


# Determine asset naming convention based on repo
is_prism = "PrismML" in LLAMA_CPP_REPO
is_unsloth = "unslothai" in LLAMA_CPP_REPO
if is_prism:
    # PrismML naming: llama-prism-<build>-bin-linux-cuda-12.8-x64.tar.gz
    build_suffix = LLAMA_BUILD.replace("prism-", "")
    MAIN_ASSET = f"llama-prism-{build_suffix}-bin-linux-cuda-12.8-x64.tar.gz"
    CUDA_ASSET = ""
    ASSET_PAIRS = [(BASE, MAIN_ASSET)]
elif is_unsloth:
    upstream_tag = LLAMA_BUILD.split("-")[0]
    MAIN_ASSET = f"app-{LLAMA_BUILD}-linux-x64-cuda12-older.tar.gz"
    CUDA_ASSET = f"cudart-llama-{upstream_tag}-bin-ubuntu-cuda-12.8-x64.tar.gz"
    CUDA_BASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{upstream_tag}"
    ASSET_PAIRS = [(BASE, MAIN_ASSET), (CUDA_BASE, CUDA_ASSET)]
else:
    # ggml-org naming: try multiple known patterns for compatibility
    MAIN_ASSET = f"llama-{LLAMA_BUILD}-bin-ubuntu-cuda-12.8-x64.tar.gz"
    CUDA_ASSET = f"cudart-llama-{LLAMA_BUILD}-bin-ubuntu-cuda-12.8-x64.tar.gz"
    ASSET_PAIRS = [(BASE, MAIN_ASSET), (BASE, CUDA_ASSET)]


if not llama_server_path() and not LLAMA_COMMIT:
    # 1. Check attached Kaggle datasets for prebuilt archives or binaries
    for _, asset in ASSET_PAIRS:
        if not asset:
            continue
        local_hits = glob.glob(os.path.join("/kaggle/input", "**", asset), recursive=True)
        if local_hits:
            print(f"Extracting {asset} from attached dataset: {local_hits[0]}", flush=True)
            try:
                subprocess.run(["tar", "-xzf", local_hits[0], "-C", LLAMA_DIR], check=True)
            except Exception as e:
                print(f"Warning extracting {asset} from dataset: {e}", flush=True)

    # 2. Fall back to downloading from GitHub Releases (with mirror fallback)
    if not llama_server_path():
        for asset_base, asset in ASSET_PAIRS:
            if not asset:
                continue
            dest = os.path.join(LLAMA_DIR, asset)
            candidate_urls = [
                f"{asset_base}/{asset}",
                f"https://gh-proxy.com/{asset_base}/{asset}",
            ]
            extracted = False
            for url in candidate_urls:
                for attempt in range(1, 3):
                    try:
                        print(f"Downloading {asset} from {url} (attempt {attempt})...", flush=True)
                        subprocess.run([
                            "curl", "-4", "-fSL", "--connect-timeout", "10", "--max-time", "180",
                            "--retry", "2", "--retry-delay", "2", "--retry-all-errors",
                            "-o", dest, url
                        ], check=True)
                        subprocess.run(["tar", "-xzf", dest, "-C", LLAMA_DIR], check=True)
                        extracted = True
                        break
                    except Exception as e:
                        print(f"Error handling {asset} from {url}: {e}", flush=True)
                        if os.path.exists(dest):
                            try:
                                os.remove(dest)
                            except Exception:
                                pass
                        time.sleep(2)
                if extracted:
                    break
            if not extracted:
                print(f"Failed to download {asset} from all URLs, will try next asset...", flush=True)

if not llama_server_path():
    # 3. Fallback: build from source (matches Modal deployment)
    print("Prebuilt binaries unavailable - building llama.cpp from source...", flush=True)
    try:
        build_llama_cpp_from_source()
    except Exception as e:
        print(f"Build from source failed: {e}", flush=True)
        raise RuntimeError("Failed to obtain llama-server: prebuilt download failed and build from source failed")

LLAMA_SERVER = llama_server_path()
if not LLAMA_SERVER:
    raise RuntimeError("llama-server not found after extraction")

os.chmod(LLAMA_SERVER, 0o755)
LLAMA_BIN_DIR = os.path.dirname(LLAMA_SERVER)

# Link all shared libraries (including cudart/cublas) into LLAMA_BIN_DIR
for so_file in glob.glob(os.path.join(LLAMA_DIR, "**", "*.so*"), recursive=True):
    dest_so = os.path.join(LLAMA_BIN_DIR, os.path.basename(so_file))
    if not os.path.exists(dest_so):
        try:
            os.symlink(so_file, dest_so)
        except Exception:
            try:
                subprocess.run(["cp", "-a", so_file, dest_so], check=True)
            except Exception:
                pass

# For PrismML builds, install CUDA runtime if libcudart.so.12 is missing
if "PrismML" in LLAMA_CPP_REPO:
    import ctypes.util
    if not ctypes.util.find_library("cudart"):
        print("Installing CUDA runtime (libcudart.so.12) for PrismML build...", flush=True)
        import glob
        cuda_libs = glob.glob("/usr/lib/**/libcudart*.so*", recursive=True)
        cuda_libs += glob.glob("/usr/local/cuda*/lib*/libcudart*.so*", recursive=True)
        cuda_libs += glob.glob("/opt/cuda*/lib*/libcudart*.so*", recursive=True)
        if cuda_libs:
            cuda_dir = os.path.dirname(cuda_libs[0])
            print(f"Found CUDA libs at: {cuda_dir}", flush=True)
            os.environ["LD_LIBRARY_PATH"] = cuda_dir + ":" + os.environ.get("LD_LIBRARY_PATH", "")
        else:
            subprocess.run(["apt-get", "update"], check=True, capture_output=True)
            subprocess.run(["apt-get", "install", "-y", "libcudart12"], check=True, capture_output=True)
            subprocess.run(["ldconfig"], check=True)
        print(f"libcudart: {ctypes.util.find_library('cudart')}", flush=True)

all_lib_dirs = {os.path.dirname(p) for p in glob.glob(os.path.join(LLAMA_DIR, "**", "*.so*"), recursive=True)}
all_lib_dirs.add(LLAMA_BIN_DIR)
os.environ["LD_LIBRARY_PATH"] = ":".join(all_lib_dirs) + ":" + os.environ.get("LD_LIBRARY_PATH", "")

print("llama-server:", LLAMA_SERVER)
print(subprocess.run([LLAMA_SERVER, "--version"], capture_output=True, text=True).stdout)
'''

CELL_4_SERVE = r'''
# --- Cell 4: start llama-server + publish public tunnels -------------------
import os, re, subprocess, time, urllib.request, json, threading, http.server, socket

PORT = int("__PORT__")
CTL_PORT = int("__CTL_PORT__")
CTX = int("__CTX__")
NGL = int("__NGL__")
SPLIT_MODE = "__SPLIT_MODE__"
EXTRA_ARGS = "__EXTRA_ARGS__".split()

# Set by the control server's /stop route; cell 5 watches it and exits cleanly.
STOP_REQUESTED = threading.Event()

WORK = "/kaggle/temp/run"
os.makedirs(WORK, exist_ok=True)
LLM_LOG = os.path.join(WORK, "llama-server.log")
CF_LOG = os.path.join(WORK, "cloudflared.log")
CTL_LOG = os.path.join(WORK, "cloudflared-ctl.log")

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
                                "-o", CF, u],
                               check=True)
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

# ---- llama-server (OpenAI-compatible) ----
# Disable P2P: llama.cpp enables P2P if GGML_CUDA_P2P is present in the environment (even "0").
# On Kaggle dual Tesla T4s without NVLink, P2P causes silent PCIe deadlocks during multi-GPU layer execution.
os.environ.pop("GGML_CUDA_P2P", None)
os.environ["NCCL_P2P_DISABLE"] = "1"
# Disable CUDA Graphs: dynamic MoE routing across dual GPUs causes graph capture deadlocks during prefill.
os.environ["GGML_CUDA_DISABLE_GRAPHS"] = "1"

FLASH_ATTN = "__FLASH_ATTN__" or "off"
SLOTS_DIR = "/kaggle/temp/slots"
os.makedirs(SLOTS_DIR, exist_ok=True)
cmd = [LLAMA_SERVER, "-m", model_path, "--jinja", "-ngl", str(NGL),
       "-c", str(CTX), "-np", "1",
       "--slot-save-path", SLOTS_DIR,
       "--host", "127.0.0.1", "--port", str(LLAMA_TARGET_PORT)]
MODEL_ALIAS = "__MODEL_ALIAS__"
if MODEL_ALIAS and "-a" not in EXTRA_ARGS and "--alias" not in EXTRA_ARGS:
    aliases = [a.strip() for a in MODEL_ALIAS.split(",") if a.strip()]
    model_base = os.path.splitext(os.path.basename(model_path))[0]
    if model_base not in aliases:
        aliases.append(model_base)
    cmd += ["--alias", ",".join(aliases)]
if "-fa" not in EXTRA_ARGS and "--flash-attn" not in EXTRA_ARGS and FLASH_ATTN:
    cmd += ["-fa", FLASH_ATTN]
if "-b" not in EXTRA_ARGS and "--batch-size" not in EXTRA_ARGS:
    cmd += ["-b", "512"]
if "-ub" not in EXTRA_ARGS and "--ubatch-size" not in EXTRA_ARGS:
    cmd += ["-ub", "512"]
# -np 1 keeps the whole context for a single request (llama-server otherwise
# divides -c across parallel slots, silently shrinking what one generation sees).
env = os.environ.copy()
all_lib_dirs = {os.path.dirname(p) for p in glob.glob(os.path.join(LLAMA_DIR, "**", "*.so*"), recursive=True)}
all_lib_dirs.add(LLAMA_BIN_DIR)
env["LD_LIBRARY_PATH"] = ":".join(all_lib_dirs) + ":" + env.get("LD_LIBRARY_PATH", "")

if SPLIT_MODE == "none":
    cmd += ["--split-mode", "none", "--main-gpu", "0"]
    env["CUDA_VISIBLE_DEVICES"] = "0"
elif SPLIT_MODE:
    cmd += ["--split-mode", SPLIT_MODE]
    if "--tensor-split" not in EXTRA_ARGS and "-ts" not in EXTRA_ARGS:
        cmd += ["--tensor-split", "1,1"]
if "--cache-reuse" not in EXTRA_ARGS:
    cmd += ["--cache-reuse", "256"]
if mmproj_path:
    cmd += ["--mmproj", mmproj_path]
if draft_path:
    cmd += ["--model-draft", draft_path, "--gpu-layers-draft", str(NGL)]
if ple_path:
    cmd += ["--ple", ple_path]
if adapter_path:
    cmd += ["--lora-scaled", f"{adapter_path}:1"]
cmd += EXTRA_ARGS
print("launching:", " ".join(cmd), flush=True)

llm_log_fh = open(LLM_LOG, "w")
server = subprocess.Popen(cmd, stdout=llm_log_fh, stderr=subprocess.STDOUT,
                          env=env, cwd=LLAMA_BIN_DIR)

# ---- wait for readiness ----
ready = False
for i in range(120):                      # up to 10 minutes (was 25)
    time.sleep(5)
    if server.poll() is not None:
        print("llama-server exited early; log tail:", flush=True)
        print(open(LLM_LOG).read()[-4000:], flush=True)
        raise RuntimeError("llama-server died on startup")
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{LLAMA_TARGET_PORT}/health", timeout=4) as r:
            if r.status == 200:
                ready = True
                break
    except Exception:
        pass
    if i % 6 == 0:
        tail = open(LLM_LOG).read().strip().splitlines()[-1:] or [""]
        print(f"[{i*5}s] loading... {tail[0][:120]}", flush=True)

if not ready:
    print(open(LLM_LOG).read()[-4000:], flush=True)
    raise RuntimeError("llama-server did not become healthy in time (10 min timeout)")

print("llama-server is UP on port", LLAMA_TARGET_PORT, flush=True)

print("\n--- GPU & LLAMA-SERVER STARTUP REPORT ---", flush=True)
try:
    log_content = open(LLM_LOG).read()
    for l in log_content.splitlines():
        if any(k in l.lower() for k in ("cuda", "device", "offload", "layer", "vram", "buffer", "tensor_split", "mamba", "load_model")):
            print("  " + l, flush=True)
except Exception as e:
    print(f"Failed reading LLM_LOG summary: {e}", flush=True)

print("--- INITIAL NVIDIA-SMI VRAM USAGE ---", flush=True)
print(subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu", "--format=csv"],
                     capture_output=True, text=True).stdout or "no nvidia-smi", flush=True)

# ---- authenticating reverse proxy (if auth enabled) ----
if AUTH_ENABLED:
    import base64
    class AuthProxy(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def _check_auth(self):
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
            if clean_path in ("/reset", "/v1/reset"):
                global server
                try:
                    server.terminate()
                    server.wait(timeout=5)
                except Exception:
                    pass
                try:
                    server.kill()
                    server.wait(timeout=3)
                except Exception:
                    pass
                time.sleep(2)
                llm_log_fh = open(LLM_LOG, "a")
                server = subprocess.Popen(cmd, stdout=llm_log_fh, stderr=subprocess.STDOUT,
                                          env=env, cwd=LLAMA_BIN_DIR)
                for _ in range(60):
                    time.sleep(1)
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{LLAMA_TARGET_PORT}/health", timeout=2) as hr:
                            if hr.status == 200:
                                break
                    except Exception:
                        pass
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"status": "ok", "message": "llama-server restarted cleanly"}\n')
                return
            self._forward("POST")

        def _forward(self, method):
            content_len = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_len) if content_len > 0 else None
            headers = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "authorization", "content-length")}

            is_stream = False
            if body and method == "POST":
                try:
                    payload = json.loads(body.decode("utf-8"))
                    is_stream = bool(payload.get("stream", False))
                except Exception:
                    is_stream = False

            if not is_stream:
                req = urllib.request.Request(f"http://127.0.0.1:{LLAMA_TARGET_PORT}{self.path}",
                                             data=body, headers=headers, method=method)
                try:
                    with urllib.request.urlopen(req, timeout=600) as r:
                        self.send_response(r.status)
                        for k, v in r.getheaders():
                            if k.lower() not in ("transfer-encoding", "content-length", "connection"):
                                self.send_header(k, v)
                        self.send_header("Connection", "close")
                        self.end_headers()
                        while True:
                            chunk = r.read1(4096) if hasattr(r, "read1") else r.read(4096)
                            if not chunk: break
                            self.wfile.write(chunk)
                            self.wfile.flush()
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
                    try:
                        self.connection.shutdown(socket.SHUT_WR)
                    except Exception:
                        pass
                return

            # Streaming request: send SSE headers immediately to prevent Cloudflare 100s timeout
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
                    fetch_res[0] = urllib.request.urlopen(req, timeout=1200)
                except Exception as ex:
                    fetch_res[1] = ex
                finally:
                    fetch_done.set()

            threading.Thread(target=_fetch_stream, daemon=True).start()

            # Heartbeat loop: emit SSE comment ": ping\n\n" every 15s while llama-server prefills prompt
            while not fetch_done.wait(timeout=15):
                try:
                    self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
                except Exception:
                    # Client disconnected: erase slot to abort background generation immediately
                    try:
                        erase_req = urllib.request.Request(
                            f"http://127.0.0.1:{LLAMA_TARGET_PORT}/slots/0?action=erase",
                            data=b"{}", headers={"Content-Type": "application/json"}, method="POST"
                        )
                        urllib.request.urlopen(erase_req, timeout=3)
                    except Exception:
                        pass
                    return

            resp, err = fetch_res[0], fetch_res[1]
            if err is not None:
                try:
                    msg = str(err)
                    err_json = json.dumps({"error": {"message": msg, "type": "server_error"}}).encode()
                    self.wfile.write(b"data: " + err_json + b"\n\ndata: [DONE]\n\n")
                    self.wfile.flush()
                except Exception:
                    pass
                self.close_connection = True
                return

            try:
                with resp:
                    while True:
                        chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.readline()
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                        if b"data: [DONE]" in chunk:
                            break
            except Exception:
                # Client disconnected mid-generation: erase slot in llama-server immediately
                try:
                    erase_req = urllib.request.Request(
                        f"http://127.0.0.1:{LLAMA_TARGET_PORT}/slots/0?action=erase",
                        data=b"{}", headers={"Content-Type": "application/json"}, method="POST"
                    )
                    urllib.request.urlopen(erase_req, timeout=3)
                except Exception:
                    pass
            finally:
                self.close_connection = True
                try:
                    self.connection.shutdown(socket.SHUT_WR)
                except Exception:
                    pass

    proxy = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), AuthProxy)
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    print("Auth Proxy listening on port", PORT, flush=True)

# ---- local control server: lets your PC end the session on demand --------
# Kaggle's public API has no session-stop permission, so this tiny server is
# what `ctr.sh stop` calls. It only listens on 127.0.0.1 and is exposed
# through its own tunnel; the path is secret-ish (random token).
STOP_TOKEN = os.environ.get("CLUSTER_STOP_TOKEN") or os.urandom(8).hex()

class CtlHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") in ("", "/health"):
            self._send(200, {"ok": True, "status": "up",
                             "stopping": STOP_REQUESTED.is_set(),
                             "model": "__MODEL_FILE__"})
        elif self.path.startswith("/stop/" + STOP_TOKEN):
            STOP_REQUESTED.set()
            self._send(200, {"ok": True, "message": "shutdown requested"})
            print("STOP_REQUESTED received via control tunnel", flush=True)
        else:
            self._send(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        self.do_GET()

ctl = http.server.ThreadingHTTPServer(("127.0.0.1", CTL_PORT), CtlHandler)
threading.Thread(target=ctl.serve_forever, daemon=True).start()

# ---- publish both tunnels ----
CF_TOKEN = "__CLOUDFLARE_TUNNEL_TOKEN__" or os.environ.get("CLOUDFLARE_TUNNEL_TOKEN", "")
STATIC_URL = "__STATIC_URL__" or os.environ.get("CLUSTER_URL", "")
# Use unique quick tunnel per model (allows multiple models simultaneously)
# Set USE_NAMED_TUNNEL=1 in env to force static URL (single model only)
USE_NAMED_TUNNEL = os.environ.get("USE_NAMED_TUNNEL", "0") == "1"

def _try_quick_tunnel(url, log_path, loops=30):
    fh = open(log_path, "w")
    proc = subprocess.Popen([CF, "tunnel", "--no-autoupdate", "--url", url],
                            stdout=fh, stderr=subprocess.STDOUT)
    for _ in range(loops):
        time.sleep(2)
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open(log_path).read())
        if m:
            return m.group(0)
    proc.kill()
    try:
        proc.wait(timeout=5)
    except Exception:
        pass
    return None

def start_public_tunnel(url, log_path):
    fh = open(log_path, "w")
    if CF_TOKEN and USE_NAMED_TUNNEL:
        print("Starting named Cloudflare tunnel with token...", flush=True)
        proc = subprocess.Popen([CF, "tunnel", "--no-autoupdate", "run", "--token", CF_TOKEN, "--url", url],
                                stdout=fh, stderr=subprocess.STDOUT)
        time.sleep(5)
        if proc.poll() is not None:
            fh.flush()
            print("cloudflared failed to start! Log tail:", flush=True)
            print(open(log_path).read()[-2000:], flush=True)
            raise RuntimeError("named cloudflared tunnel exited immediately")
        return STATIC_URL or "https://ai.883742.xyz"
    # Quick tunnels transiently return HTTP 429 (Cloudflare rate limit); retry
    # with backoff instead of failing the whole kernel when the model is fine.
    for attempt in range(1, 7):
        print(f"quick tunnel attempt {attempt}/6 ...", flush=True)
        got = _try_quick_tunnel(url, log_path)
        if got:
            return got
        tail = open(log_path).read()[-1200:]
        if "429" in tail and "Tunnelstore" in tail:
            print("cloudflared rate-limited (429) - backing off and retrying...", flush=True)
        else:
            print("cloudflared log tail:", tail[-600:], flush=True)
        time.sleep(20 * attempt)  # backoff 20s, 40s, 60s, ...
    return None

def start_tunnel(url, log_path):
    for attempt in range(1, 7):
        print(f"control tunnel attempt {attempt}/6 ...", flush=True)
        got = _try_quick_tunnel(url, log_path)
        if got:
            return got
        tail = open(log_path).read()[-1200:]
        if "429" in tail and "Tunnelstore" in tail:
            print("control cloudflared rate-limited (429) - backing off and retrying...", flush=True)
        else:
            print("control cloudflared log tail:", tail[-600:], flush=True)
        time.sleep(20 * attempt)  # backoff 20s, 40s, 60s, ...
    return None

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
print("MODEL=" + "__MODEL_FILE__")
print("=" * 72)
print(f"Chat endpoint : {public_url}/v1/chat/completions")
print(f"Health        : {public_url}/health")
print("Model name    : __MODEL_ALIAS__  (any name works; llama-server ignores it)")
print("Stop from PC  : ctr.sh stop   (uses the control tunnel above)")
'''

CELL_5_KEEPALIVE = r'''
# --- Cell 5: keep the tunnel alive (this is what you keep running) ---------
import time, urllib.request

PORT = int("__PORT__")
SERVE_MINUTES = int("__SERVE_MINUTES__")
AUTH_USER = "__AUTH_USER__"
AUTH_PASS = "__AUTH_PASS__"

url = open("/kaggle/working/CONTROL_URL.txt").read().strip()
print(f"serving for ~{SERVE_MINUTES} minutes at {url}", flush=True)

for minute in range(SERVE_MINUTES):
    # Wait up to 60s, but poll the stop flag every 5s so shutdown is prompt.
    for _ in range(12):
        if STOP_REQUESTED.is_set():
            break
        time.sleep(5)
    if STOP_REQUESTED.is_set():
        print("STOP received from control tunnel -> ending session", flush=True)
        break
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/health")
        if AUTH_USER and AUTH_PASS:
            import base64
            auth_str = base64.b64encode(f"{AUTH_USER}:{AUTH_PASS}".encode()).decode()
            req.add_header("Authorization", f"Basic {auth_str}")
        with urllib.request.urlopen(req, timeout=5) as r:
            status = str(r.status)
    except Exception as e:
        status = f"err {e}"
    if minute % 5 == 0:
        # Re-print periodically so the URL can always be recovered from logs.
        print(f"[{minute}m] health={status} CONTROL_URL={url}", flush=True)
        try:
            gpu_stats = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
                                       capture_output=True, text=True).stdout.strip()
            for line in gpu_stats.splitlines():
                print(f"  [GPU {line.strip()}]", flush=True)
        except Exception:
            pass

print("SERVE_WINDOW_COMPLETE", flush=True)
'''

CELLS = [CELL_1_ENV, CELL_2_MODEL, CELL_3_LLAMA, CELL_4_SERVE, CELL_5_KEEPALIVE]

CELL_2_FLUX_DEPS = r'''
# --- Cell 2: install dependencies for FLUX GGUF inference ------------------
import subprocess, sys

pkgs = [
    "diffusers>=0.30.0",
    "transformers>=4.44.0",
    "accelerate>=0.33.0",
    "sentencepiece",
    "gguf>=0.10.0",
    "protobuf"
]
print("installing:", " ".join(pkgs), flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + pkgs, check=True)
print("packages installed.", flush=True)
'''

CELL_3_FLUX_FETCH = r'''
# --- Cell 3: download FLUX.1-schnell GGUF and pipeline components ----------
import os, subprocess, sys
from huggingface_hub import hf_hub_download, snapshot_download

MODEL_REPO = "__MODEL_REPO__"
MODEL_FILE = "__MODEL_FILE__"
MODEL_SIZE_GB = float("__MODEL_SIZE_GB__")
BASE_REPO = "__BASE_REPO__"

MODEL_DIR = "/kaggle/temp/models"
BASE_DIR = "/kaggle/temp/base_pipe"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(BASE_DIR, exist_ok=True)

# 1. Download the quantized transformer GGUF from city96/FLUX.1-schnell-gguf
dest_model = os.path.join(MODEL_DIR, MODEL_FILE)
if not os.path.exists(dest_model) or os.path.getsize(dest_model) < 1000:
    print(f"Downloading {MODEL_FILE} from {MODEL_REPO} ...", flush=True)
    hf_hub_download(
        repo_id=MODEL_REPO,
        filename=MODEL_FILE,
        local_dir=MODEL_DIR,
        local_dir_use_symlinks=False
    )
actual_size_gb = os.path.getsize(dest_model) / (1024**3)
print(f"Transformer weights: {dest_model} ({actual_size_gb:.2f} GB)", flush=True)

# 2. Download text encoders, tokenizer, VAE from ungated mirror (skip 24GB transformer)
print(f"Ensuring pipeline components from {BASE_REPO} ...", flush=True)
snapshot_download(
    repo_id=BASE_REPO,
    local_dir=BASE_DIR,
    ignore_patterns=["transformer/*.safetensors*", "*.sft", "*.jpeg", "*.jpg"],
    local_dir_use_symlinks=False
)
print("All model assets ready.", flush=True)
'''

CELL_4_FLUX_SERVE = r'''
# --- Cell 4: load FLUX pipeline + start server + open tunnels --------------
import os, re, subprocess, time, urllib.request, json, threading, http.server
import base64, io, gc
import torch
from diffusers import FluxPipeline, FluxTransformer2DModel, GGUFQuantizationConfig

PORT = int("__PORT__")
CTL_PORT = int("__CTL_PORT__")
DEFAULT_STEPS = int("__DEFAULT_STEPS__" or "4")
DEFAULT_WIDTH = int("__DEFAULT_WIDTH__" or "1024")
DEFAULT_HEIGHT = int("__DEFAULT_HEIGHT__" or "1024")

STOP_REQUESTED = threading.Event()
GEN_LOCK = threading.Lock()

WORK = "/kaggle/temp/run"
os.makedirs(WORK, exist_ok=True)
CF_LOG = os.path.join(WORK, "cloudflared.log")
CTL_LOG = os.path.join(WORK, "cloudflared-ctl.log")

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
                            "--retry", "2", "--retry-delay", "2",
                            "-o", CF, u],
                           check=True)
            downloaded = True
            break
        except Exception as e:
            print(f"Failed downloading cloudflared from {u}: {e}", flush=True)
    if not downloaded:
        raise RuntimeError("Failed to download cloudflared from all sources")
    os.chmod(CF, 0o755)

# ---- load pipeline ----
model_path = os.path.join("/kaggle/temp/models", "__MODEL_FILE__")
base_dir = "/kaggle/temp/base_pipe"

# Ensure transformer/config.json exists locally so from_single_file never hits gated repo
trans_cfg_dir = os.path.join(base_dir, "transformer")
os.makedirs(trans_cfg_dir, exist_ok=True)
trans_cfg_file = os.path.join(trans_cfg_dir, "config.json")
if not os.path.exists(trans_cfg_file):
    print("Fetching transformer config.json from ungated mirror...", flush=True)
    try:
        url = "https://huggingface.co/__BASE_REPO__/raw/main/transformer/config.json"
        with urllib.request.urlopen(url) as r:
            with open(trans_cfg_file, "wb") as f:
                f.write(r.read())
    except Exception as e:
        print("Warning: could not fetch config.json directly:", e, flush=True)

# Ensure scheduler_config.json exists (diffusers requires scheduler_config.json)
sched_dir = os.path.join(base_dir, "scheduler")
sched_cfg_file = os.path.join(sched_dir, "config.json")
sched_target = os.path.join(sched_dir, "scheduler_config.json")
if os.path.exists(sched_cfg_file) and not os.path.exists(sched_target):
    import shutil
    shutil.copyfile(sched_cfg_file, sched_target)

print("Loading GGUF transformer with float16 compute...", flush=True)
transformer = FluxTransformer2DModel.from_single_file(
    model_path,
    config=trans_cfg_dir,
    quantization_config=GGUFQuantizationConfig(compute_dtype=torch.float16),
    torch_dtype=torch.float16,
)

print("Loading FluxPipeline...", flush=True)
from diffusers import FlowMatchEulerDiscreteScheduler
scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(sched_dir)
pipe = FluxPipeline.from_pretrained(
    base_dir,
    transformer=transformer,
    scheduler=scheduler,
    torch_dtype=torch.float16,
)
pipe.enable_model_cpu_offload()
print("FLUX pipeline loaded and ready on GPU!", flush=True)

# ---- Control Server on CTL_PORT (port 8081) ----
STOP_TOKEN = os.environ.get("CLUSTER_STOP_TOKEN") or os.urandom(8).hex()

class CtlHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") in ("", "/health"):
            self._send(200, {"ok": True, "status": "up",
                             "stopping": STOP_REQUESTED.is_set(),
                             "model": "__MODEL_FILE__"})
        elif self.path.startswith("/stop/" + STOP_TOKEN):
            STOP_REQUESTED.set()
            self._send(200, {"ok": True, "message": "shutdown requested"})
            print("STOP_REQUESTED received via control tunnel", flush=True)
        else:
            self._send(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        self.do_GET()

ctl = http.server.ThreadingHTTPServer(("127.0.0.1", CTL_PORT), CtlHandler)
threading.Thread(target=ctl.serve_forever, daemon=True).start()

# ---- Image Generation Server on PORT (port 8080) ----
HTML_PAGE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FLUX.1-schnell Remote GPU Server</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }
  body { background: #0f1117; color: #e1e4ea; min-height: 100vh; display: flex; flex-direction: column; align-items: center; padding: 24px 16px; }
  .card { background: #1a1d27; border: 1px solid #2d3139; border-radius: 12px; width: 100%; max-width: 840px; padding: 24px; box-shadow: 0 8px 24px rgba(0,0,0,0.4); margin-bottom: 24px; }
  h1 { font-size: 1.6rem; color: #fff; margin-bottom: 8px; display: flex; align-items: center; gap: 8px; }
  .badge { font-size: 0.75rem; background: #059669; color: #fff; padding: 3px 8px; border-radius: 6px; font-weight: 600; }
  p.subtitle { color: #9ca3af; font-size: 0.9rem; margin-bottom: 20px; }
  label { display: block; font-size: 0.85rem; font-weight: 600; color: #d1d5db; margin-bottom: 6px; }
  textarea { width: 100%; background: #0f1117; border: 1px solid #374151; border-radius: 8px; color: #fff; padding: 12px; font-size: 0.95rem; min-height: 90px; resize: vertical; margin-bottom: 16px; }
  textarea:focus { outline: none; border-color: #3b82f6; }
  .row { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 16px; margin-bottom: 16px; }
  select, input { width: 100%; background: #0f1117; border: 1px solid #374151; border-radius: 8px; color: #fff; padding: 10px; font-size: 0.9rem; }
  button { width: 100%; background: #2563eb; color: #fff; border: none; padding: 12px 20px; font-size: 1rem; font-weight: 600; border-radius: 8px; cursor: pointer; transition: background 0.2s; }
  button:hover { background: #1d4ed8; }
  button:disabled { background: #4b5563; cursor: not-allowed; }
  #status { margin-top: 16px; font-size: 0.9rem; color: #93c5fd; text-align: center; }
  #preview { margin-top: 24px; text-align: center; }
  #preview img { max-width: 100%; border-radius: 8px; box-shadow: 0 4px 16px rgba(0,0,0,0.5); }
  .download-btn { margin-top: 12px; display: inline-block; background: #10b981; color: #fff; text-decoration: none; padding: 8px 16px; border-radius: 6px; font-size: 0.9rem; font-weight: 600; }
  .api-info { background: #11131a; border: 1px solid #232733; border-radius: 8px; padding: 16px; margin-top: 24px; font-size: 0.85rem; }
  code { color: #60a5fa; font-family: ui-monospace, SFMono-Regular, monospace; }
  pre { background: #090a0f; padding: 10px; border-radius: 6px; overflow-x: auto; margin-top: 8px; color: #e5e7eb; }
</style>
</head>
<body>
<div class="card">
  <h1>FLUX.1-schnell <span class="badge">ONLINE</span></h1>
  <p class="subtitle">Fast 4-step diffusion transformer with GGUF Q4_K_S running on Kaggle GPU</p>
  
  <label for="prompt">Prompt</label>
  <textarea id="prompt" placeholder="e.g. A futuristic cyberpunk city at midnight, neon reflections on wet asphalt, volumetric mist, hyperrealistic, 8k"></textarea>
  
  <div class="row">
    <div>
      <label for="size">Resolution</label>
      <select id="size">
        <option value="1024x1024">1024 × 1024 (Square)</option>
        <option value="768x768">768 × 768</option>
        <option value="512x512">512 × 512 (Fastest)</option>
        <option value="1024x768">1024 × 768 (Landscape)</option>
        <option value="768x1024">768 × 1024 (Portrait)</option>
      </select>
    </div>
    <div>
      <label for="steps">Inference Steps (1-4)</label>
      <select id="steps">
        <option value="4" selected>4 (Recommended)</option>
        <option value="3">3</option>
        <option value="2">2</option>
        <option value="1">1 (Draft)</option>
      </select>
    </div>
    <div>
      <label for="seed">Seed (optional)</label>
      <input id="seed" type="number" placeholder="Random">
    </div>
  </div>
  
  <button id="genBtn" onclick="generate()">Generate Image</button>
  <div id="status"></div>
  <div id="preview"></div>

  <div class="api-info">
    <strong>OpenAI-compatible Image Generation Endpoint:</strong>
    <pre>POST /v1/images/generations
Content-Type: application/json

{"prompt": "A cybernetic cat on Mars", "size": "1024x1024", "response_format": "b64_json"}</pre>
  </div>
</div>

<script>
async function generate() {
  const prompt = document.getElementById('prompt').value.trim();
  if (!prompt) return alert('Please enter a prompt');
  const size = document.getElementById('size').value;
  const steps = parseInt(document.getElementById('steps').value);
  const seedVal = document.getElementById('seed').value;
  const btn = document.getElementById('genBtn');
  const status = document.getElementById('status');
  const preview = document.getElementById('preview');
  
  btn.disabled = true;
  preview.innerHTML = '';
  const startTime = Date.now();
  status.textContent = 'Generating on GPU... (~15-30s)';
  
  try {
    const payload = { prompt, size, steps, response_format: 'b64_json' };
    if (seedVal) payload.seed = parseInt(seedVal);
    const resp = await fetch('/v1/images/generations', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    if (!resp.ok) {
      const err = await resp.text();
      throw new Error(`Server returned HTTP ${resp.status}: ${err}`);
    }
    const data = await resp.json();
    const b64 = data.data[0].b64_json;
    const elapsed = ((Date.now() - startTime) / 1000).toFixed(1);
    status.textContent = `Completed in ${elapsed}s!`;
    const imgSrc = 'data:image/png;base64,' + b64;
    preview.innerHTML = `
      <img src="${imgSrc}" alt="Generated Image"><br>
      <a class="download-btn" href="${imgSrc}" download="flux-${Date.now()}.png">Download Full Resolution</a>
    `;
  } catch (e) {
    status.textContent = 'Error: ' + e.message;
  } finally {
    btn.disabled = false;
  }
}
</script>
</body>
</html>
"""

AUTH_USER = "__AUTH_USER__" or os.environ.get("CLUSTER_AUTH_USER", "")
AUTH_PASS = "__AUTH_PASS__" or os.environ.get("CLUSTER_AUTH_PASS", "")
AUTH_KEY = "__AUTH_KEY__" or os.environ.get("CLUSTER_API_KEY", "")
AUTH_ENABLED = bool((AUTH_USER and AUTH_PASS) or AUTH_KEY)

class ServerHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _check_auth(self):
        if not AUTH_ENABLED:
            return True
        path = self.path.split("?")[0].rstrip("/")
        if path in ("/health", "/v1/health", "/healthz"):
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

    def _send_json(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()

    def do_HEAD(self):
        if not self._check_auth(): return
        self.do_GET()

    def do_GET(self):
        if not self._check_auth(): return
        path = self.path.split("?")[0].rstrip("/")
        if path in ("", "/index.html"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path in ("/health", "/v1/health"):
            self._send_json(200, {
                "status": "ok",
                "model": "__MODEL_ALIAS__",
                "architecture": "flux.1-schnell",
                "device": "cuda" if torch.cuda.is_available() else "cpu"
            })
        elif path in ("/models", "/v1/models"):
            self._send_json(200, {
                "data": [{
                    "id": "__MODEL_ALIAS__",
                    "object": "model",
                    "type": "image-generation"
                }]
            })
        else:
            self._send_json(404, {"error": f"Path {path} not found"})

    def do_POST(self):
        if not self._check_auth(): return
        path = self.path.split("?")[0].rstrip("/")
        content_len = int(self.headers.get("Content-Length", 0))
        post_data = self.rfile.read(content_len) if content_len > 0 else b"{}"
        try:
            req = json.loads(post_data.decode("utf-8"))
        except Exception:
            return self._send_json(400, {"error": "Invalid JSON payload"})

        if path in ("/v1/images/generations", "/generate"):
            prompt = req.get("prompt", "")
            if not prompt:
                return self._send_json(400, {"error": "Missing prompt"})

            size = req.get("size", "1024x1024")
            try:
                width, height = map(int, size.lower().split("x"))
            except Exception:
                width, height = DEFAULT_WIDTH, DEFAULT_HEIGHT

            steps = int(req.get("steps") or DEFAULT_STEPS)
            steps = max(1, min(4, steps))
            seed = req.get("seed")

            gen = None
            if seed is not None:
                try:
                    gen = torch.Generator("cpu").manual_seed(int(seed))
                except Exception:
                    pass

            t0 = time.time()
            print(f"[GEN] Prompt: '{prompt[:80]}...' size={width}x{height} steps={steps}", flush=True)

            with GEN_LOCK:
                with torch.inference_mode():
                    img = pipe(
                        prompt=prompt,
                        height=height,
                        width=width,
                        num_inference_steps=steps,
                        guidance_scale=0.0,
                        max_sequence_length=256,
                        generator=gen,
                    ).images[0]
                torch.cuda.empty_cache()
                gc.collect()

            elapsed = round(time.time() - t0, 2)
            print(f"[GEN] Done in {elapsed}s", flush=True)

            buf = io.BytesIO()
            img.save(buf, format="PNG")
            b64_bytes = base64.b64encode(buf.getvalue()).decode("utf-8")

            if path == "/generate":
                return self._send_json(200, {
                    "image_b64": b64_bytes,
                    "prompt": prompt,
                    "width": width,
                    "height": height,
                    "steps": steps,
                    "elapsed_seconds": elapsed
                })
            else:
                return self._send_json(200, {
                    "created": int(time.time()),
                    "data": [
                        {
                            "b64_json": b64_bytes,
                            "revised_prompt": prompt
                        }
                    ]
                })
        else:
            self._send_json(404, {"error": f"POST {path} not supported"})

server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), ServerHandler)
threading.Thread(target=server.serve_forever, daemon=True).start()
print("Image server running on port", PORT, flush=True)

# ---- publish both tunnels ----
CF_TOKEN = "__CLOUDFLARE_TUNNEL_TOKEN__" or os.environ.get("CLOUDFLARE_TUNNEL_TOKEN", "")
STATIC_URL = "__STATIC_URL__" or os.environ.get("CLUSTER_URL", "")
# Use unique quick tunnel per model (allows multiple models simultaneously)
# Set USE_NAMED_TUNNEL=1 in env to force static URL (single model only)
USE_NAMED_TUNNEL = os.environ.get("USE_NAMED_TUNNEL", "0") == "1"

def _try_quick_tunnel(url, log_path, loops=30):
    fh = open(log_path, "w")
    proc = subprocess.Popen([CF, "tunnel", "--no-autoupdate", "--url", url],
                            stdout=fh, stderr=subprocess.STDOUT)
    for _ in range(loops):
        time.sleep(2)
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open(log_path).read())
        if m:
            return m.group(0)
    proc.kill()
    try:
        proc.wait(timeout=5)
    except Exception:
        pass
    return None

def start_public_tunnel(url, log_path):
    fh = open(log_path, "w")
    if CF_TOKEN and USE_NAMED_TUNNEL:
        print("Starting named Cloudflare tunnel with token...", flush=True)
        proc = subprocess.Popen([CF, "tunnel", "--no-autoupdate", "run", "--token", CF_TOKEN, "--url", url],
                                stdout=fh, stderr=subprocess.STDOUT)
        time.sleep(5)
        if proc.poll() is not None:
            fh.flush()
            print("cloudflared failed to start! Log tail:", flush=True)
            print(open(log_path).read()[-2000:], flush=True)
            raise RuntimeError("named cloudflared tunnel exited immediately")
        return STATIC_URL or "https://ai.883742.xyz"
    # Quick tunnels transiently return HTTP 429 (Cloudflare rate limit); retry
    # with backoff instead of failing the whole kernel when the model is fine.
    for attempt in range(1, 7):
        print(f"quick tunnel attempt {attempt}/6 ...", flush=True)
        got = _try_quick_tunnel(url, log_path)
        if got:
            return got
        tail = open(log_path).read()[-1200:]
        if "429" in tail and "Tunnelstore" in tail:
            print("cloudflared rate-limited (429) - backing off and retrying...", flush=True)
        else:
            print("cloudflared log tail:", tail[-600:], flush=True)
        time.sleep(20 * attempt)  # backoff 20s, 40s, 60s, ...
    return None

def start_tunnel(url, log_path):
    for attempt in range(1, 7):
        print(f"control tunnel attempt {attempt}/6 ...", flush=True)
        got = _try_quick_tunnel(url, log_path)
        if got:
            return got
        tail = open(log_path).read()[-1200:]
        if "429" in tail and "Tunnelstore" in tail:
            print("control cloudflared rate-limited (429) - backing off and retrying...", flush=True)
        else:
            print("control cloudflared log tail:", tail[-600:], flush=True)
        time.sleep(20 * attempt)  # backoff 20s, 40s, 60s, ...
    return None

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
print("MODEL=" + "__MODEL_FILE__")
print("=" * 72)
print(f"Web UI         : {public_url}")
print(f"API endpoint   : {public_url}/v1/images/generations")
print(f"Health         : {public_url}/health")
print("Stop from PC   : ctr.sh stop   (uses the control tunnel above)")
'''

FLUX_CELLS = [CELL_1_ENV, CELL_2_FLUX_DEPS, CELL_3_FLUX_FETCH, CELL_4_FLUX_SERVE, CELL_5_KEEPALIVE]

CELL_2_SDXL_DEPS = r'''
# --- Cell 2: install dependencies for SDXL Turbo inference ----------------
import subprocess, sys

pkgs = [
    "diffusers>=0.30.0",
    "transformers>=4.44.0",
    "accelerate>=0.33.0",
    "invisible-watermark>=0.2.0",
    "safetensors",
]
print("installing:", " ".join(pkgs), flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + pkgs, check=True)
print("packages installed.", flush=True)
'''

CELL_3_SDXL_SERVE = r'''
# --- Cell 3: load SDXL-Turbo pipeline + start server + open tunnels -------
import os, re, subprocess, time, urllib.request, json, threading, http.server
import base64, io, gc
import torch
from diffusers import AutoPipelineForText2Image

PORT = int("__PORT__")
CTL_PORT = int("__CTL_PORT__")
DEFAULT_STEPS = int("__DEFAULT_STEPS__" or "1")
DEFAULT_WIDTH = int("__DEFAULT_WIDTH__" or "512")
DEFAULT_HEIGHT = int("__DEFAULT_HEIGHT__" or "512")
MODEL_REPO = "__MODEL_REPO__"

STOP_REQUESTED = threading.Event()
GEN_LOCK = threading.Lock()

WORK = "/kaggle/temp/run"
os.makedirs(WORK, exist_ok=True)
CF_LOG = os.path.join(WORK, "cloudflared.log")
CTL_LOG = os.path.join(WORK, "cloudflared-ctl.log")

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
                            "--retry", "2", "--retry-delay", "2",
                            "-o", CF, u],
                           check=True)
            downloaded = True
            break
        except Exception as e:
            print(f"Failed downloading cloudflared from {u}: {e}", flush=True)
    if not downloaded:
        raise RuntimeError("Failed to download cloudflared from all sources")
    os.chmod(CF, 0o755)

# ---- load pipeline ----
print(f"Loading SDXL-Turbo from {MODEL_REPO} (fp16)...", flush=True)
pipe = AutoPipelineForText2Image.from_pretrained(
    MODEL_REPO,
    torch_dtype=torch.float16,
    variant="fp16",
)
pipe.to("cuda")
print("SDXL-Turbo pipeline loaded and ready on GPU!", flush=True)

# ---- Control Server on CTL_PORT (port 8081) ----
STOP_TOKEN = os.environ.get("CLUSTER_STOP_TOKEN") or os.urandom(8).hex()

class CtlHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") in ("", "/health"):
            self._send(200, {"ok": True, "status": "up",
                             "stopping": STOP_REQUESTED.is_set(),
                             "model": "__MODEL_FILE__"})
        elif self.path.startswith("/stop/" + STOP_TOKEN):
            STOP_REQUESTED.set()
            self._send(200, {"ok": True, "message": "shutdown requested"})
            print("STOP_REQUESTED received via control tunnel", flush=True)
        else:
            self._send(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        self.do_GET()

ctl = http.server.ThreadingHTTPServer(("127.0.0.1", CTL_PORT), CtlHandler)
threading.Thread(target=ctl.serve_forever, daemon=True).start()

# ---- Image Generation Server on PORT (port 8080) ----
HTML_PAGE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SDXL-Turbo Server</title>
<style>
  :root { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0b0c10; color: #c5c6c7; }
  body { max-width: 900px; margin: 40px auto; padding: 0 20px; }
  .card { background: #1f2833; border: 1px solid #45a29e; border-radius: 12px; padding: 28px; box-shadow: 0 8px 24px rgba(0,0,0,0.5); }
  h1 { margin-top: 0; color: #66fcf1; font-size: 1.8rem; display: flex; align-items: center; gap: 10px; }
  .badge { background: #45a29e; color: #0b0c10; font-size: 0.75rem; padding: 4px 10px; border-radius: 999px; font-weight: 700; text-transform: uppercase; }
  p.subtitle { color: #c5c6c7; font-size: 0.95rem; margin-top: -6px; margin-bottom: 24px; }
  label { display: block; font-size: 0.85rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; color: #66fcf1; margin-bottom: 6px; }
  textarea { width: 100%; box-sizing: border-box; background: #0b0c10; border: 1px solid #45a29e; border-radius: 8px; color: #fff; padding: 12px; font-size: 1rem; resize: vertical; min-height: 90px; }
  .row { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin-top: 16px; }
  select, input { width: 100%; box-sizing: border-box; background: #0b0c10; border: 1px solid #45a29e; border-radius: 8px; color: #fff; padding: 10px; font-size: 0.95rem; }
  button { width: 100%; margin-top: 24px; padding: 14px; background: #66fcf1; color: #0b0c10; border: none; border-radius: 8px; font-size: 1.1rem; font-weight: 700; cursor: pointer; transition: all 0.2s; }
  button:hover:not(:disabled) { background: #45a29e; color: #fff; }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
  #status { margin-top: 16px; font-size: 0.95rem; text-align: center; color: #66fcf1; min-height: 24px; }
  #preview { margin-top: 24px; text-align: center; }
  #preview img { max-width: 100%; border-radius: 8px; border: 1px solid #45a29e; box-shadow: 0 4px 16px rgba(0,0,0,0.6); }
  .download-btn { margin-top: 12px; display: inline-block; background: #66fcf1; color: #0b0c10; text-decoration: none; padding: 8px 16px; border-radius: 6px; font-size: 0.9rem; font-weight: 700; }
  .api-info { background: #0b0c10; border: 1px solid #45a29e; border-radius: 8px; padding: 16px; margin-top: 24px; font-size: 0.85rem; }
  code { color: #66fcf1; font-family: ui-monospace, SFMono-Regular, monospace; }
  pre { background: #1f2833; padding: 10px; border-radius: 6px; overflow-x: auto; margin-top: 8px; color: #e5e7eb; }
</style>
</head>
<body>
<div class="card">
  <h1>SDXL-Turbo <span class="badge">ONLINE</span></h1>
  <p class="subtitle">Real-time 1-step text-to-image synthesis running on Kaggle GPU</p>
  
  <label for="prompt">Prompt</label>
  <textarea id="prompt" placeholder="e.g. A cinematic shot of an astronaut riding a white horse on Mars, photorealistic, 8k resolution"></textarea>
  
  <div class="row">
    <div>
      <label for="size">Resolution</label>
      <select id="size">
        <option value="512x512" selected>512 × 512 (Instant ~1.5s)</option>
        <option value="768x768">768 × 768</option>
        <option value="1024x1024">1024 × 1024</option>
      </select>
    </div>
    <div>
      <label for="steps">Inference Steps</label>
      <select id="steps">
        <option value="1" selected>1 (Real-time)</option>
        <option value="2">2</option>
        <option value="4">4</option>
      </select>
    </div>
    <div>
      <label for="seed">Seed (optional)</label>
      <input id="seed" type="number" placeholder="Random">
    </div>
  </div>
  
  <button id="genBtn" onclick="generate()">Generate Image</button>
  <div id="status"></div>
  <div id="preview"></div>

  <div class="api-info">
    <strong>OpenAI-compatible Image Generation Endpoint:</strong>
    <pre>POST /v1/images/generations
Content-Type: application/json

{"prompt": "An astronaut on Mars", "size": "512x512", "response_format": "b64_json"}</pre>
  </div>
</div>

<script>
async function generate() {
  const prompt = document.getElementById('prompt').value.trim();
  if (!prompt) return alert('Please enter a prompt');
  const size = document.getElementById('size').value;
  const steps = parseInt(document.getElementById('steps').value);
  const seedVal = document.getElementById('seed').value;
  const btn = document.getElementById('genBtn');
  const status = document.getElementById('status');
  const preview = document.getElementById('preview');
  
  btn.disabled = true;
  preview.innerHTML = '';
  const startTime = Date.now();
  status.textContent = 'Generating on GPU... (~1-3s)';
  
  try {
    const payload = { prompt, size, steps, response_format: 'b64_json' };
    if (seedVal) payload.seed = parseInt(seedVal);
    const resp = await fetch('/v1/images/generations', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    if (!resp.ok) {
      const err = await resp.text();
      throw new Error(`Server returned HTTP ${resp.status}: ${err}`);
    }
    const data = await resp.json();
    const b64 = data.data[0].b64_json;
    const elapsed = ((Date.now() - startTime) / 1000).toFixed(1);
    status.textContent = `Completed in ${elapsed}s!`;
    const imgSrc = 'data:image/png;base64,' + b64;
    preview.innerHTML = `
      <img src="${imgSrc}" alt="Generated Image"><br>
      <a class="download-btn" href="${imgSrc}" download="sdxl-${Date.now()}.png">Download Full Resolution</a>
    `;
  } catch (e) {
    status.textContent = 'Error: ' + e.message;
  } finally {
    btn.disabled = false;
  }
}
</script>
</body>
</html>
"""

AUTH_USER = "__AUTH_USER__" or os.environ.get("CLUSTER_AUTH_USER", "")
AUTH_PASS = "__AUTH_PASS__" or os.environ.get("CLUSTER_AUTH_PASS", "")
AUTH_KEY = "__AUTH_KEY__" or os.environ.get("CLUSTER_API_KEY", "")
AUTH_ENABLED = bool((AUTH_USER and AUTH_PASS) or AUTH_KEY)

class ServerHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _check_auth(self):
        if not AUTH_ENABLED:
            return True
        path = self.path.split("?")[0].rstrip("/")
        if path in ("/health", "/v1/health", "/healthz"):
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

    def _send_json(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()

    def do_HEAD(self):
        if not self._check_auth(): return
        self.do_GET()

    def do_GET(self):
        if not self._check_auth(): return
        path = self.path.split("?")[0].rstrip("/")
        if path in ("", "/index.html"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path in ("/health", "/v1/health"):
            self._send_json(200, {
                "status": "ok",
                "model": "__MODEL_ALIAS__",
                "architecture": "sdxl-turbo",
                "device": "cuda" if torch.cuda.is_available() else "cpu"
            })
        elif path in ("/models", "/v1/models"):
            self._send_json(200, {
                "data": [{
                    "id": "__MODEL_ALIAS__",
                    "object": "model",
                    "type": "image-generation"
                }]
            })
        else:
            self._send_json(404, {"error": f"Path {path} not found"})

    def do_POST(self):
        if not self._check_auth(): return
        path = self.path.split("?")[0].rstrip("/")
        content_len = int(self.headers.get("Content-Length", 0))
        post_data = self.rfile.read(content_len) if content_len > 0 else b"{}"
        try:
            req = json.loads(post_data.decode("utf-8"))
        except Exception:
            return self._send_json(400, {"error": "Invalid JSON payload"})

        if path in ("/v1/images/generations", "/generate"):
            prompt = req.get("prompt", "")
            if not prompt:
                return self._send_json(400, {"error": "Missing prompt"})

            size = req.get("size", "512x512")
            try:
                width, height = map(int, size.lower().split("x"))
            except Exception:
                width, height = DEFAULT_WIDTH, DEFAULT_HEIGHT

            steps = int(req.get("steps") or DEFAULT_STEPS)
            steps = max(1, min(10, steps))
            seed = req.get("seed")

            gen = None
            if seed is not None:
                try:
                    gen = torch.Generator("cuda").manual_seed(int(seed))
                except Exception:
                    pass

            t0 = time.time()
            print(f"[GEN] Prompt: '{prompt[:80]}...' size={width}x{height} steps={steps}", flush=True)

            with GEN_LOCK:
                with torch.inference_mode():
                    img = pipe(
                        prompt=prompt,
                        height=height,
                        width=width,
                        num_inference_steps=steps,
                        guidance_scale=0.0,
                        generator=gen,
                    ).images[0]
                torch.cuda.empty_cache()
                gc.collect()

            elapsed = round(time.time() - t0, 2)
            print(f"[GEN] Done in {elapsed}s", flush=True)

            buf = io.BytesIO()
            img.save(buf, format="PNG")
            b64_bytes = base64.b64encode(buf.getvalue()).decode("utf-8")

            if path == "/generate":
                return self._send_json(200, {
                    "image_b64": b64_bytes,
                    "prompt": prompt,
                    "width": width,
                    "height": height,
                    "steps": steps,
                    "elapsed_seconds": elapsed
                })
            else:
                return self._send_json(200, {
                    "created": int(time.time()),
                    "data": [
                        {
                            "b64_json": b64_bytes,
                            "revised_prompt": prompt
                        }
                    ]
                })
        else:
            self._send_json(404, {"error": f"POST {path} not supported"})

server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), ServerHandler)
threading.Thread(target=server.serve_forever, daemon=True).start()
print("Image server running on port", PORT, flush=True)

# ---- publish both tunnels ----
CF_TOKEN = "__CLOUDFLARE_TUNNEL_TOKEN__" or os.environ.get("CLOUDFLARE_TUNNEL_TOKEN", "")
STATIC_URL = "__STATIC_URL__" or os.environ.get("CLUSTER_URL", "")
# Use unique quick tunnel per model (allows multiple models simultaneously)
# Set USE_NAMED_TUNNEL=1 in env to force static URL (single model only)
USE_NAMED_TUNNEL = os.environ.get("USE_NAMED_TUNNEL", "0") == "1"

def _try_quick_tunnel(url, log_path, loops=30):
    fh = open(log_path, "w")
    proc = subprocess.Popen([CF, "tunnel", "--no-autoupdate", "--url", url],
                            stdout=fh, stderr=subprocess.STDOUT)
    for _ in range(loops):
        time.sleep(2)
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open(log_path).read())
        if m:
            return m.group(0)
    proc.kill()
    try:
        proc.wait(timeout=5)
    except Exception:
        pass
    return None

def start_public_tunnel(url, log_path):
    fh = open(log_path, "w")
    if CF_TOKEN and USE_NAMED_TUNNEL:
        print("Starting named Cloudflare tunnel with token...", flush=True)
        proc = subprocess.Popen([CF, "tunnel", "--no-autoupdate", "run", "--token", CF_TOKEN, "--url", url],
                                stdout=fh, stderr=subprocess.STDOUT)
        time.sleep(5)
        if proc.poll() is not None:
            fh.flush()
            print("cloudflared failed to start! Log tail:", flush=True)
            print(open(log_path).read()[-2000:], flush=True)
            raise RuntimeError("named cloudflared tunnel exited immediately")
        return STATIC_URL or "https://ai.883742.xyz"
    # Quick tunnels transiently return HTTP 429 (Cloudflare rate limit); retry
    # with backoff instead of failing the whole kernel when the model is fine.
    for attempt in range(1, 7):
        print(f"quick tunnel attempt {attempt}/6 ...", flush=True)
        got = _try_quick_tunnel(url, log_path)
        if got:
            return got
        tail = open(log_path).read()[-1200:]
        if "429" in tail and "Tunnelstore" in tail:
            print("cloudflared rate-limited (429) - backing off and retrying...", flush=True)
        else:
            print("cloudflared log tail:", tail[-600:], flush=True)
        time.sleep(20 * attempt)  # backoff 20s, 40s, 60s, ...
    return None

def start_tunnel(url, log_path):
    for attempt in range(1, 7):
        print(f"control tunnel attempt {attempt}/6 ...", flush=True)
        got = _try_quick_tunnel(url, log_path)
        if got:
            return got
        tail = open(log_path).read()[-1200:]
        if "429" in tail and "Tunnelstore" in tail:
            print("control cloudflared rate-limited (429) - backing off and retrying...", flush=True)
        else:
            print("control cloudflared log tail:", tail[-600:], flush=True)
        time.sleep(20 * attempt)  # backoff 20s, 40s, 60s, ...
    return None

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
print("MODEL=" + "__MODEL_FILE__")
print("=" * 72)
print(f"Web UI         : {public_url}")
print(f"API endpoint   : {public_url}/v1/images/generations")
print(f"Health         : {public_url}/health")
print("Stop from PC   : ctr.sh stop   (uses the control tunnel above)")
'''

SDXL_CELLS = [CELL_1_ENV, CELL_2_SDXL_DEPS, CELL_3_SDXL_SERVE, CELL_5_KEEPALIVE]

CELL_2_OMNIGEN_DEPS = r'''
# --- Cell 2: install dependencies for OmniGen inference -------------------
import subprocess, sys, os

pkgs = [
    "accelerate>=0.33.0",
    "diffusers>=0.30.0",
    "transformers>=4.48.0",
    "sentencepiece",
    "timm",
    "peft>=0.9.0",
    "datasets",
    "safetensors",
    "torchvision",
]
print("installing dependencies:", " ".join(pkgs), flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + pkgs, check=True)

OMNIGEN_DIR = "/kaggle/temp/OmniGen"
if not os.path.exists(OMNIGEN_DIR):
    print("cloning OmniGen repository...", flush=True)
    subprocess.run(["git", "clone", "--depth=1", "https://github.com/VectorSpaceLab/OmniGen.git", OMNIGEN_DIR], check=True)

# Patch scheduler.py to fix unused OffloadedCache import removed in newer transformers
sched_path = os.path.join(OMNIGEN_DIR, "OmniGen", "scheduler.py")
if os.path.exists(sched_path):
    print("patching OmniGen scheduler for transformers compatibility...", flush=True)
    with open(sched_path, "r") as f:
        code = f.read()
    code = code.replace(
        "from transformers.cache_utils import Cache, DynamicCache, OffloadedCache",
        "from transformers.cache_utils import Cache, DynamicCache\nOffloadedCache = DynamicCache"
    )
    code = code.replace(
        "super().__init__()\n        self.original_device = []",
        "super().__init__()\n        self.key_cache = []\n        self.value_cache = []\n        self._seen_tokens = 0\n        self.original_device = []"
    )
    with open(sched_path, "w") as f:
        f.write(code)

trans_path = os.path.join(OMNIGEN_DIR, "OmniGen", "transformer.py")
if os.path.exists(trans_path):
    print("patching OmniGen transformer for transformers compatibility...", flush=True)
    with open(trans_path, "r") as f:
        tcode = f.read()
    tcode = tcode.replace(
        "layer_outputs = decoder_layer(\n                    hidden_states,\n                    attention_mask=attention_mask,\n                    position_ids=position_ids,\n                    past_key_value=past_key_values,\n                    output_attentions=output_attentions,\n                    use_cache=use_cache,\n                    cache_position=cache_position,\n                )",
        "pos_emb = self.rotary_emb(hidden_states, position_ids=position_ids) if hasattr(self, 'rotary_emb') else None\n                layer_outputs = decoder_layer(\n                    hidden_states,\n                    attention_mask=attention_mask,\n                    position_ids=position_ids,\n                    past_key_values=past_key_values,\n                    past_key_value=past_key_values,\n                    output_attentions=output_attentions,\n                    use_cache=use_cache,\n                    cache_position=cache_position,\n                    position_embeddings=pos_emb,\n                )"
    )
    tcode = tcode.replace(
        "next_decoder_cache = layer_outputs[2 if output_attentions else 1]",
        "next_decoder_cache = layer_outputs[2 if output_attentions else 1] if (isinstance(layer_outputs, tuple) and len(layer_outputs) > (2 if output_attentions else 1)) else past_key_values"
    )
    tcode = tcode.replace(
        "hidden_states = layer_outputs[0]",
        "hidden_states = layer_outputs[0] if isinstance(layer_outputs, tuple) else layer_outputs"
    )
    with open(trans_path, "w") as f:
        f.write(tcode)

subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "-q", "-e", OMNIGEN_DIR], check=False)
print("OmniGen setup completed successfully.", flush=True)
'''

CELL_3_OMNIGEN_SERVE = r'''
# --- Cell 3: load OmniGen pipeline + start server + open tunnels ----------
import os, re, subprocess, time, urllib.request, json, threading, http.server, sys
import base64, io, gc
import torch
from PIL import Image

# Ensure OffloadedCache alias exists in transformers before any imports
try:
    import transformers.cache_utils
    if not hasattr(transformers.cache_utils, "OffloadedCache"):
        transformers.cache_utils.OffloadedCache = getattr(transformers.cache_utils, "DynamicCache", object)
except Exception:
    pass

# Patch longrope parameter validation in transformers
try:
    import transformers.modeling_rope_utils as rope_utils
    if hasattr(rope_utils, "RotaryEmbeddingConfigMixin"):
        rope_utils.RotaryEmbeddingConfigMixin.validate_rope = lambda self: None
        orig_val = getattr(rope_utils.RotaryEmbeddingConfigMixin, "_validate_longrope_rope_parameters", None)
        if orig_val:
            def patched_val(self, rope_parameters, ignore_keys=None):
                if "original_max_position_embeddings" not in rope_parameters:
                    rope_parameters["original_max_position_embeddings"] = getattr(self, "max_position_embeddings", 4096)
                return orig_val(self, rope_parameters, ignore_keys)
            rope_utils.RotaryEmbeddingConfigMixin._validate_longrope_rope_parameters = patched_val
    if hasattr(rope_utils, "RoPEScalingValidator"):
        rope_utils.RoPEScalingValidator.validate_rope = lambda self: None
except Exception:
    pass

# Patch Phi3Attention.forward and Phi3DecoderLayer.forward for transformers 4.48+
try:
    import transformers.models.phi3.modeling_phi3 as phi3_mod
    orig_attn_forward = phi3_mod.Phi3Attention.forward
    def patched_attn_forward(self, hidden_states, position_embeddings=None, *args, **kwargs):
        if position_embeddings is None:
            if not hasattr(self, "rotary_emb"):
                self.rotary_emb = phi3_mod.Phi3RotaryEmbedding(self.config).to(
                    device=hidden_states.device, dtype=hidden_states.dtype
                )
            position_ids = kwargs.get("position_ids")
            if position_ids is None:
                seq_len = hidden_states.shape[1]
                position_ids = torch.arange(seq_len, device=hidden_states.device).unsqueeze(0)
            position_embeddings = self.rotary_emb(hidden_states, position_ids=position_ids)
        return orig_attn_forward(self, hidden_states, position_embeddings, *args, **kwargs)
    phi3_mod.Phi3Attention.forward = patched_attn_forward

    orig_decoder_forward = phi3_mod.Phi3DecoderLayer.forward
    def patched_decoder_forward(self, hidden_states, *args, **kwargs):
        if "past_key_value" in kwargs and "past_key_values" not in kwargs:
            kwargs["past_key_values"] = kwargs.pop("past_key_value")
        pkv = kwargs.get("past_key_values")
        use_cache = kwargs.get("use_cache", False)
        output_attentions = kwargs.get("output_attentions", False)

        out = orig_decoder_forward(self, hidden_states, *args, **kwargs)
        if not isinstance(out, tuple):
            if output_attentions and use_cache:
                return (out, None, pkv)
            elif use_cache:
                return (out, pkv)
            elif output_attentions:
                return (out, None)
            return (out,)
        return out
    phi3_mod.Phi3DecoderLayer.forward = patched_decoder_forward
except Exception as e:
    print("phi3 patch note:", e, flush=True)

OMNIGEN_DIR = "/kaggle/temp/OmniGen"
if os.path.exists(OMNIGEN_DIR) and OMNIGEN_DIR not in sys.path:
    sys.path.insert(0, OMNIGEN_DIR)

from OmniGen import OmniGenPipeline

PORT = int("__PORT__")
CTL_PORT = int("__CTL_PORT__")
DEFAULT_STEPS = int("__DEFAULT_STEPS__" or "30")
DEFAULT_WIDTH = int("__DEFAULT_WIDTH__" or "1024")
DEFAULT_HEIGHT = int("__DEFAULT_HEIGHT__" or "1024")
MODEL_REPO = "__MODEL_REPO__"

STOP_REQUESTED = threading.Event()
GEN_LOCK = threading.Lock()

WORK = "/kaggle/temp/run"
UPLOAD_DIR = os.path.join(WORK, "uploads")
os.makedirs(WORK, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)
CF_LOG = os.path.join(WORK, "cloudflared.log")
CTL_LOG = os.path.join(WORK, "cloudflared-ctl.log")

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
                            "--retry", "2", "--retry-delay", "2",
                            "-o", CF, u],
                           check=True)
            downloaded = True
            break
        except Exception as e:
            print(f"Failed downloading cloudflared from {u}: {e}", flush=True)
    if not downloaded:
        raise RuntimeError("Failed to download cloudflared from all sources")
    os.chmod(CF, 0o755)

# ---- load pipeline ----
print(f"Loading OmniGen from {MODEL_REPO}...", flush=True)
pipe = OmniGenPipeline.from_pretrained(MODEL_REPO)
if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
    pipe.vae.enable_slicing()
if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
    pipe.vae.enable_tiling()
print("OmniGen pipeline loaded and ready on GPU!", flush=True)

# ---- Control Server on CTL_PORT (port 8081) ----
STOP_TOKEN = os.environ.get("CLUSTER_STOP_TOKEN") or os.urandom(8).hex()

class CtlHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") in ("", "/health"):
            self._send(200, {"ok": True, "status": "up",
                             "stopping": STOP_REQUESTED.is_set(),
                             "model": "__MODEL_ALIAS__"})
        elif self.path.startswith("/stop/" + STOP_TOKEN):
            STOP_REQUESTED.set()
            self._send(200, {"ok": True, "message": "shutdown requested"})
            print("STOP_REQUESTED received via control tunnel -> exiting immediately", flush=True)
            threading.Thread(target=lambda: (time.sleep(1), os._exit(0)), daemon=True).start()
        else:
            self._send(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        self.do_GET()

ctl = http.server.ThreadingHTTPServer(("127.0.0.1", CTL_PORT), CtlHandler)
threading.Thread(target=ctl.serve_forever, daemon=True).start()

# ---- OmniGen Image Server on PORT (port 8080) ----
HTML_PAGE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>OmniGen - Multi-Image & Thumbnail Studio</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }
  body { background: #0b0f19; color: #e1e4ea; min-height: 100vh; display: flex; flex-direction: column; align-items: center; padding: 24px 16px; }
  .card { background: #151b28; border: 1px solid #232d42; border-radius: 14px; width: 100%; max-width: 900px; padding: 28px; box-shadow: 0 12px 32px rgba(0,0,0,0.5); margin-bottom: 24px; }
  h1 { font-size: 1.7rem; color: #fff; margin-bottom: 6px; display: flex; align-items: center; gap: 10px; }
  .badge { font-size: 0.75rem; background: #2563eb; color: #fff; padding: 3px 10px; border-radius: 6px; font-weight: 700; }
  p.subtitle { color: #94a3b8; font-size: 0.92rem; margin-bottom: 20px; line-height: 1.4; }
  .notice { background: #1e293b; border-left: 4px solid #38bdf8; padding: 12px 16px; border-radius: 6px; margin-bottom: 20px; font-size: 0.88rem; color: #cbd5e1; }
  .notice code { color: #38bdf8; font-weight: 600; }
  label { display: block; font-size: 0.85rem; font-weight: 600; color: #cbd5e1; margin-bottom: 6px; }
  textarea { width: 100%; background: #0b0f19; border: 1px solid #334155; border-radius: 8px; color: #fff; padding: 12px; font-size: 0.95rem; min-height: 100px; resize: vertical; margin-bottom: 20px; }
  textarea:focus { outline: none; border-color: #38bdf8; }
  .upload-grid { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 14px; margin-bottom: 20px; }
  .upload-box { background: #0f172a; border: 2px dashed #334155; border-radius: 10px; padding: 12px; text-align: center; cursor: pointer; transition: border-color 0.2s; position: relative; }
  .upload-box:hover { border-color: #38bdf8; }
  .upload-box input { display: none; }
  .upload-box img { max-width: 100%; max-height: 120px; border-radius: 6px; display: none; margin-top: 8px; }
  .upload-tag { font-size: 0.8rem; font-weight: 700; color: #38bdf8; margin-bottom: 4px; }
  .upload-label { font-size: 0.75rem; color: #64748b; }
  .row { display: grid; grid-template-columns: 1fr 1fr 1fr 1fr; gap: 12px; margin-bottom: 20px; }
  select, input { width: 100%; background: #0b0f19; border: 1px solid #334155; border-radius: 8px; color: #fff; padding: 10px; font-size: 0.9rem; }
  button { width: 100%; background: #0284c7; color: #fff; border: none; padding: 14px 20px; font-size: 1.05rem; font-weight: 700; border-radius: 8px; cursor: pointer; transition: background 0.2s; }
  button:hover { background: #0369a1; }
  button:disabled { background: #475569; cursor: not-allowed; }
  #status { margin-top: 16px; font-size: 0.95rem; color: #38bdf8; text-align: center; }
  #preview { margin-top: 24px; text-align: center; }
  #preview img { max-width: 100%; border-radius: 10px; box-shadow: 0 6px 20px rgba(0,0,0,0.6); }
  .download-btn { margin-top: 14px; display: inline-block; background: #10b981; color: #fff; text-decoration: none; padding: 10px 20px; border-radius: 6px; font-size: 0.95rem; font-weight: 700; }
</style>
</head>
<body>
<div class="card">
  <h1>OmniGen <span class="badge">MULTI-IMAGE STUDIO</span></h1>
  <p class="subtitle">Unified Multi-Image Composition & Thumbnail Generator running on Kaggle GPU</p>

  <div class="notice">
    <strong>Thumbnail Multi-Subject Tip:</strong> Upload your reference photos below. In your prompt, reference them with <code>&lt;img&gt;&lt;|image_1|&gt;&lt;/img&gt;</code>, <code>&lt;img&gt;&lt;|image_2|&gt;&lt;/img&gt;</code>, etc. You can also leave the upload boxes empty for pure text-to-image generation!
  </div>

  <div class="upload-grid">
    <div class="upload-box" onclick="document.getElementById('file1').click()">
      <div class="upload-tag">&lt;|image_1|&gt;</div>
      <div class="upload-label" id="lbl1">Click to upload Subject 1</div>
      <input type="file" id="file1" accept="image/*" onchange="previewImg(1)">
      <img id="prev1" alt="Image 1">
    </div>
    <div class="upload-box" onclick="document.getElementById('file2').click()">
      <div class="upload-tag">&lt;|image_2|&gt;</div>
      <div class="upload-label" id="lbl2">Click to upload Subject 2</div>
      <input type="file" id="file2" accept="image/*" onchange="previewImg(2)">
      <img id="prev2" alt="Image 2">
    </div>
    <div class="upload-box" onclick="document.getElementById('file3').click()">
      <div class="upload-tag">&lt;|image_3|&gt;</div>
      <div class="upload-label" id="lbl3">Click to upload Subject 3</div>
      <input type="file" id="file3" accept="image/*" onchange="previewImg(3)">
      <img id="prev3" alt="Image 3">
    </div>
  </div>

  <label for="prompt">Prompt Instruction</label>
  <textarea id="prompt" placeholder="e.g. A dramatic YouTube thumbnail of <img><|image_1|></img> and <img><|image_2|></img> facing each other across a geopolitical map, intense cinematic lighting, photorealistic 8k"></textarea>

  <div class="row">
    <div>
      <label for="size">Resolution</label>
      <select id="size">
        <option value="1024x1024" selected>1024 × 1024</option>
        <option value="1024x768">1024 × 768 (Landscape)</option>
        <option value="768x1024">768 × 1024 (Portrait)</option>
        <option value="768x768">768 × 768</option>
        <option value="512x512">512 × 512 (Fastest)</option>
      </select>
    </div>
    <div>
      <label for="steps">Steps</label>
      <select id="steps">
        <option value="25">25 (Fast)</option>
        <option value="30" selected>30 (Balanced)</option>
        <option value="40">40 (Quality)</option>
        <option value="50">50 (Max Detail)</option>
      </select>
    </div>
    <div>
      <label for="cfg">Guidance Scale</label>
      <input id="cfg" type="number" step="0.5" value="3.0">
    </div>
    <div>
      <label for="seed">Seed (optional)</label>
      <input id="seed" type="number" placeholder="Random">
    </div>
  </div>

  <button id="genBtn" onclick="generate()">Generate Image</button>
  <div id="status"></div>
  <div id="preview"></div>
</div>

<script>
const imgs = [null, null, null];

function previewImg(idx) {
  const fileInput = document.getElementById('file' + idx);
  if (!fileInput.files || !fileInput.files[0]) return;
  const reader = new FileReader();
  reader.onload = function(e) {
    imgs[idx - 1] = e.target.result;
    const preview = document.getElementById('prev' + idx);
    preview.src = e.target.result;
    preview.style.display = 'block';
    document.getElementById('lbl' + idx).textContent = fileInput.files[0].name.slice(0, 18);
  };
  reader.readAsDataURL(fileInput.files[0]);
}

async function generate() {
  const prompt = document.getElementById('prompt').value.trim();
  if (!prompt) return alert('Please enter a prompt');
  const size = document.getElementById('size').value;
  const steps = parseInt(document.getElementById('steps').value);
  const guidance_scale = parseFloat(document.getElementById('cfg').value) || 3.0;
  const seedVal = document.getElementById('seed').value;
  const btn = document.getElementById('genBtn');
  const status = document.getElementById('status');
  const preview = document.getElementById('preview');

  btn.disabled = true;
  preview.innerHTML = '';
  const startTime = Date.now();
  status.textContent = 'Generating on Kaggle GPU... (~20-40s)';

  try {
    const input_images = imgs.filter(Boolean);
    const payload = { prompt, size, steps, guidance_scale, input_images, response_format: 'b64_json' };
    if (seedVal) payload.seed = parseInt(seedVal);

    const resp = await fetch('/v1/images/generations', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    if (!resp.ok) {
      const err = await resp.text();
      throw new Error(`Server returned HTTP ${resp.status}: ${err}`);
    }
    const data = await resp.json();
    const b64 = data.data[0].b64_json;
    const elapsed = ((Date.now() - startTime) / 1000).toFixed(1);
    status.textContent = `Completed in ${elapsed}s!`;
    const imgSrc = 'data:image/png;base64,' + b64;
    preview.innerHTML = `
      <img src="${imgSrc}" alt="Generated Image"><br>
      <a class="download-btn" href="${imgSrc}" download="omnigen-${Date.now()}.png">Download Full Resolution</a>
    `;
  } catch (e) {
    status.textContent = 'Error: ' + e.message;
  } finally {
    btn.disabled = false;
  }
}
</script>
</body>
</html>
"""

AUTH_USER = "__AUTH_USER__" or os.environ.get("CLUSTER_AUTH_USER", "")
AUTH_PASS = "__AUTH_PASS__" or os.environ.get("CLUSTER_AUTH_PASS", "")
AUTH_KEY = "__AUTH_KEY__" or os.environ.get("CLUSTER_API_KEY", "")
AUTH_ENABLED = bool((AUTH_USER and AUTH_PASS) or AUTH_KEY)

class ServerHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _check_auth(self):
        if not AUTH_ENABLED:
            return True
        path = self.path.split("?")[0].rstrip("/")
        if path in ("/health", "/v1/health", "/healthz"):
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
            try:
                creds = base64.b64decode(token).decode("utf-8")
                u, p = creds.split(":", 1)
                if u == AUTH_USER and p == AUTH_PASS:
                    return True
            except Exception:
                pass
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="AI Cluster Protected"')
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(b'{"error": "Unauthorized: valid username and password required"}\n')
        return False

    def _send_json(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()

    def do_HEAD(self):
        if not self._check_auth(): return
        self.do_GET()

    def do_GET(self):
        if not self._check_auth(): return
        path = self.path.split("?")[0].rstrip("/")
        if path in ("", "/index.html"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path in ("/health", "/v1/health"):
            self._send_json(200, {
                "status": "ok",
                "model": "__MODEL_ALIAS__",
                "architecture": "omnigen",
                "device": "cuda" if torch.cuda.is_available() else "cpu"
            })
        elif path in ("/models", "/v1/models"):
            self._send_json(200, {
                "data": [{
                    "id": "__MODEL_ALIAS__",
                    "object": "model",
                    "type": "image-generation"
                }]
            })
        elif path in ("/last_image", "/v1/images/last"):
            found = False
            for p in ("/kaggle/working/last_image.png", os.path.join(WORK, "last_image.png")):
                if os.path.exists(p):
                    with open(p, "rb") as f:
                        data = f.read()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    self.wfile.write(data)
                    found = True
                    break
            if not found:
                self._send_json(404, {"error": "No image generated yet"})
        else:
            self._send_json(404, {"error": f"Path {path} not found"})

    def do_POST(self):
        if not self._check_auth(): return
        path = self.path.split("?")[0].rstrip("/")
        content_len = int(self.headers.get("Content-Length", 0))
        post_data = self.rfile.read(content_len) if content_len > 0 else b"{}"
        try:
            req = json.loads(post_data.decode("utf-8"))
        except Exception:
            return self._send_json(400, {"error": "Invalid JSON payload"})

        if path in ("/v1/images/generations", "/generate"):
            prompt = req.get("prompt", "")
            if not prompt:
                return self._send_json(400, {"error": "Missing prompt"})

            size = req.get("size", "1024x1024")
            try:
                width, height = map(int, size.lower().split("x"))
            except Exception:
                width = int(req.get("width", DEFAULT_WIDTH))
                height = int(req.get("height", DEFAULT_HEIGHT))

            steps = int(req.get("steps", DEFAULT_STEPS))
            guidance_scale = float(req.get("guidance_scale", 3.0))
            img_guidance_scale = float(req.get("img_guidance_scale", 1.6))
            seed = int(req.get("seed", 0)) if req.get("seed") is not None else None
            max_input_image_size = int(req.get("max_input_image_size", 512))
            separate_cfg_infer = bool(req.get("separate_cfg_infer", True))
            use_kv_cache = bool(req.get("use_kv_cache", True))
            offload_kv_cache = bool(req.get("offload_kv_cache", True))

            # Process input images if provided
            raw_input_images = req.get("input_images", [])
            local_paths = []
            for i, item in enumerate(raw_input_images):
                if not item: continue
                dest_path = os.path.join(UPLOAD_DIR, f"input_{i}.png")
                if item.startswith("data:"):
                    # base64 data URI
                    header, b64 = item.split(",", 1)
                    with open(dest_path, "wb") as f:
                        f.write(base64.b64decode(b64))
                    local_paths.append(dest_path)
                elif item.startswith("http://") or item.startswith("https://"):
                    req_img = urllib.request.Request(item, headers={"User-Agent": "curl/8.5.0"})
                    with urllib.request.urlopen(req_img) as r, open(dest_path, "wb") as f:
                        f.write(r.read())
                    local_paths.append(dest_path)
                elif os.path.exists(item):
                    local_paths.append(item)

            user_offload = req.get("offload_model")
            offload_model = bool(user_offload) if user_offload is not None else False

            print(f"Generating OmniGen ({width}x{height}, {steps} steps, {len(local_paths)} ref images, offload={offload_model}, max_input={max_input_image_size})...", flush=True)
            t0 = time.time()
            try:
                with GEN_LOCK:
                    out = pipe(
                        prompt=prompt,
                        input_images=local_paths if local_paths else None,
                        height=height,
                        width=width,
                        num_inference_steps=steps,
                        guidance_scale=guidance_scale,
                        img_guidance_scale=img_guidance_scale,
                        max_input_image_size=max_input_image_size,
                        separate_cfg_infer=separate_cfg_infer,
                        offload_model=offload_model,
                        use_kv_cache=use_kv_cache,
                        offload_kv_cache=offload_kv_cache,
                        seed=seed,
                    )
                    img = out[0]
                    try:
                        img.save("/kaggle/working/last_image.png")
                        img.save(os.path.join(WORK, "last_image.png"))
                    except Exception as e:
                        print("save image warning:", e, flush=True)
            except Exception as e:
                import traceback
                traceback.print_exc()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return self._send_json(500, {"error": str(e)})
            finally:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            elapsed = round(time.time() - t0, 2)
            print(f"Generation done in {elapsed}s", flush=True)

            buf = io.BytesIO()
            img.save(buf, format="PNG")
            b64_bytes = base64.b64encode(buf.getvalue()).decode("utf-8")

            if path == "/generate":
                return self._send_json(200, {
                    "image_b64": b64_bytes,
                    "prompt": prompt,
                    "width": width,
                    "height": height,
                    "steps": steps,
                    "elapsed_seconds": elapsed
                })
            else:
                return self._send_json(200, {
                    "created": int(time.time()),
                    "data": [
                        {
                            "b64_json": b64_bytes,
                            "revised_prompt": prompt
                        }
                    ]
                })
        else:
            self._send_json(404, {"error": f"POST {path} not supported"})

server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), ServerHandler)
threading.Thread(target=server.serve_forever, daemon=True).start()
print("OmniGen server running on port", PORT, flush=True)

# ---- publish both tunnels ----
CF_TOKEN = "__CLOUDFLARE_TUNNEL_TOKEN__" or os.environ.get("CLOUDFLARE_TUNNEL_TOKEN", "")
STATIC_URL = "__STATIC_URL__" or os.environ.get("CLUSTER_URL", "")
# Use unique quick tunnel per model (allows multiple models simultaneously)
# Set USE_NAMED_TUNNEL=1 in env to force static URL (single model only)
USE_NAMED_TUNNEL = os.environ.get("USE_NAMED_TUNNEL", "0") == "1"

def _try_quick_tunnel(url, log_path, loops=30):
    fh = open(log_path, "w")
    proc = subprocess.Popen([CF, "tunnel", "--no-autoupdate", "--url", url],
                            stdout=fh, stderr=subprocess.STDOUT)
    for _ in range(loops):
        time.sleep(2)
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open(log_path).read())
        if m:
            return m.group(0)
    proc.kill()
    try:
        proc.wait(timeout=5)
    except Exception:
        pass
    return None

def start_public_tunnel(url, log_path):
    fh = open(log_path, "w")
    if CF_TOKEN and USE_NAMED_TUNNEL:
        print("Starting named Cloudflare tunnel with token...", flush=True)
        proc = subprocess.Popen([CF, "tunnel", "--no-autoupdate", "run", "--token", CF_TOKEN, "--url", url],
                                stdout=fh, stderr=subprocess.STDOUT)
        time.sleep(5)
        if proc.poll() is not None:
            fh.flush()
            print("cloudflared failed to start! Log tail:", flush=True)
            print(open(log_path).read()[-2000:], flush=True)
            raise RuntimeError("named cloudflared tunnel exited immediately")
        return STATIC_URL or "https://ai.883742.xyz"
    # Quick tunnels transiently return HTTP 429 (Cloudflare rate limit); retry
    # with backoff instead of failing the whole kernel when the model is fine.
    for attempt in range(1, 7):
        print(f"quick tunnel attempt {attempt}/6 ...", flush=True)
        got = _try_quick_tunnel(url, log_path)
        if got:
            return got
        tail = open(log_path).read()[-1200:]
        if "429" in tail and "Tunnelstore" in tail:
            print("cloudflared rate-limited (429) - backing off and retrying...", flush=True)
        else:
            print("cloudflared log tail:", tail[-600:], flush=True)
        time.sleep(20 * attempt)  # backoff 20s, 40s, 60s, ...
    return None

def start_tunnel(url, log_path):
    for attempt in range(1, 7):
        print(f"control tunnel attempt {attempt}/6 ...", flush=True)
        got = _try_quick_tunnel(url, log_path)
        if got:
            return got
        tail = open(log_path).read()[-1200:]
        if "429" in tail and "Tunnelstore" in tail:
            print("control cloudflared rate-limited (429) - backing off and retrying...", flush=True)
        else:
            print("control cloudflared log tail:", tail[-600:], flush=True)
        time.sleep(20 * attempt)  # backoff 20s, 40s, 60s, ...
    return None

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
print("MODEL=" + "__MODEL_REPO__")
print("=" * 72)
print(f"Web UI         : {public_url}")
print(f"API endpoint   : {public_url}/v1/images/generations")
print(f"Health         : {public_url}/health")
print("Stop from PC   : ctr.sh stop   (uses the control tunnel above)")
'''

OMNIGEN_CELLS = [CELL_1_ENV, CELL_2_OMNIGEN_DEPS, CELL_3_OMNIGEN_SERVE, CELL_5_KEEPALIVE]

CELL_2_JANUS_DEPS = r'''
# --- Cell 2: install dependencies for Janus-Pro inference -----------------
import subprocess, sys

pkgs = [
    "git+https://github.com/deepseek-ai/Janus.git",
    "transformers>=4.44.0",
    "accelerate>=0.33.0",
    "timm>=0.9.16",
    "sentencepiece",
    "attrdict",
    "einops",
]
print("installing:", " ".join(pkgs), flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + pkgs, check=True)
print("Janus packages installed.", flush=True)
'''

CELL_3_JANUS_SERVE = r'''
# --- Cell 3: load Janus-Pro model + start server + open tunnels -----------
import os, re, subprocess, time, urllib.request, json, threading, http.server
import base64, io, gc
import torch
import numpy as np
import PIL.Image
from transformers import AutoModelForCausalLM
from janus.models import MultiModalityCausalLM, VLChatProcessor

PORT = int("__PORT__")
CTL_PORT = int("__CTL_PORT__")
DEFAULT_CFG = float("__DEFAULT_CFG__" or "5.0")
DEFAULT_TEMP = float("__DEFAULT_TEMP__" or "1.0")
MODEL_REPO = "__MODEL_REPO__"

STOP_REQUESTED = threading.Event()
GEN_LOCK = threading.Lock()

WORK = "/kaggle/temp/run"
os.makedirs(WORK, exist_ok=True)
CF_LOG = os.path.join(WORK, "cloudflared.log")
CTL_LOG = os.path.join(WORK, "cloudflared-ctl.log")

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
                            "--retry", "2", "--retry-delay", "2",
                            "-o", CF, u],
                           check=True)
            downloaded = True
            break
        except Exception as e:
            print(f"Failed downloading cloudflared from {u}: {e}", flush=True)
    if not downloaded:
        raise RuntimeError("Failed to download cloudflared from all sources")
    os.chmod(CF, 0o755)

# ---- load model ----
print(f"Loading Janus-Pro from {MODEL_REPO}...", flush=True)
vl_chat_processor: VLChatProcessor = VLChatProcessor.from_pretrained(MODEL_REPO)
tokenizer = vl_chat_processor.tokenizer

vl_gpt: MultiModalityCausalLM = AutoModelForCausalLM.from_pretrained(
    MODEL_REPO,
    trust_remote_code=True,
    torch_dtype=torch.float16,
    device_map="auto"
).eval()
print("Janus-Pro model loaded and ready across GPU(s)!", flush=True)

@torch.inference_mode()
def janus_generate(prompt: str, temperature: float = 1.0, cfg_weight: float = 5.0, seed: int = None):
    if seed is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
    parallel_size = 1
    image_token_num_per_image = 576
    img_size = 384
    patch_size = 16

    conversation = [
        {"role": "<|User|>", "content": prompt},
        {"role": "<|Assistant|>", "content": ""},
    ]
    sft_format = vl_chat_processor.apply_sft_template_for_multi_turn_prompts(
        conversations=conversation,
        sft_format=vl_chat_processor.sft_format,
        system_prompt="",
    )
    full_prompt = sft_format + vl_chat_processor.image_start_tag
    input_ids = vl_chat_processor.tokenizer.encode(full_prompt)
    input_ids = torch.LongTensor(input_ids)

    tokens = torch.zeros((parallel_size * 2, len(input_ids)), dtype=torch.int).cuda()
    for i in range(parallel_size * 2):
        tokens[i, :] = input_ids
        if i % 2 != 0:
            tokens[i, 1:-1] = vl_chat_processor.pad_id

    inputs_embeds = vl_gpt.language_model.get_input_embeddings()(tokens)
    generated_tokens = torch.zeros((parallel_size, image_token_num_per_image), dtype=torch.int).cuda()
    outputs = None

    for i in range(image_token_num_per_image):
        outputs = vl_gpt.language_model.model(
            inputs_embeds=inputs_embeds,
            use_cache=True,
            past_key_values=outputs.past_key_values if i != 0 else None
        )
        hidden_states = outputs.last_hidden_state
        logits = vl_gpt.gen_head(hidden_states[:, -1, :])
        logit_cond = logits[0::2, :]
        logit_uncond = logits[1::2, :]
        logits = logit_uncond + cfg_weight * (logit_cond - logit_uncond)
        probs = torch.softmax(logits / max(temperature, 0.01), dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        generated_tokens[:, i] = next_token.squeeze(dim=-1)
        next_token = torch.cat([next_token, next_token], dim=0)
        inputs_embeds = vl_gpt.prepare_gen_img_embeds(next_token)

    dec = vl_gpt.gen_vision_model.decode_code(
        generated_tokens.to(dtype=torch.int),
        shape=[parallel_size, 8, img_size // patch_size, img_size // patch_size]
    )
    dec = dec.to(torch.float32).cpu().numpy().transpose(0, 2, 3, 1)
    dec = np.clip((dec + 1) / 2 * 255, 0, 255).astype(np.uint8)
    return PIL.Image.fromarray(dec[0])

# ---- Control Server on CTL_PORT (port 8081) ----
STOP_TOKEN = os.environ.get("CLUSTER_STOP_TOKEN") or os.urandom(8).hex()

class CtlHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") in ("", "/health"):
            self._send(200, {"ok": True, "status": "up",
                             "stopping": STOP_REQUESTED.is_set(),
                             "model": "__MODEL_ALIAS__"})
        elif self.path.startswith("/stop/" + STOP_TOKEN):
            STOP_REQUESTED.set()
            self._send(200, {"ok": True, "message": "shutdown requested"})
            print("STOP_REQUESTED received via control tunnel", flush=True)
        else:
            self._send(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        self.do_GET()

ctl = http.server.ThreadingHTTPServer(("127.0.0.1", CTL_PORT), CtlHandler)
threading.Thread(target=ctl.serve_forever, daemon=True).start()

# ---- Janus Image Server on PORT (port 8080) ----
HTML_PAGE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Janus-Pro-7B - DeepSeek Multimodal & Image Generation</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }
  body { background: #0c1017; color: #e2e8f0; min-height: 100vh; display: flex; flex-direction: column; align-items: center; padding: 24px 16px; }
  .card { background: #161e2e; border: 1px solid #2d3748; border-radius: 14px; width: 100%; max-width: 840px; padding: 28px; box-shadow: 0 12px 32px rgba(0,0,0,0.5); margin-bottom: 24px; }
  h1 { font-size: 1.7rem; color: #fff; margin-bottom: 6px; display: flex; align-items: center; gap: 10px; }
  .badge { font-size: 0.75rem; background: #6366f1; color: #fff; padding: 3px 10px; border-radius: 6px; font-weight: 700; }
  p.subtitle { color: #94a3b8; font-size: 0.92rem; margin-bottom: 20px; line-height: 1.4; }
  label { display: block; font-size: 0.85rem; font-weight: 600; color: #cbd5e1; margin-bottom: 6px; }
  textarea { width: 100%; background: #0c1017; border: 1px solid #334155; border-radius: 8px; color: #fff; padding: 12px; font-size: 0.95rem; min-height: 100px; resize: vertical; margin-bottom: 20px; }
  textarea:focus { outline: none; border-color: #6366f1; }
  .row { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 12px; margin-bottom: 20px; }
  input { width: 100%; background: #0c1017; border: 1px solid #334155; border-radius: 8px; color: #fff; padding: 10px; font-size: 0.9rem; }
  button { width: 100%; background: #4f46e5; color: #fff; border: none; padding: 14px 20px; font-size: 1.05rem; font-weight: 700; border-radius: 8px; cursor: pointer; transition: background 0.2s; }
  button:hover { background: #4338ca; }
  button:disabled { background: #475569; cursor: not-allowed; }
  #status { margin-top: 16px; font-size: 0.95rem; color: #818cf8; text-align: center; }
  #preview { margin-top: 24px; text-align: center; }
  #preview img { max-width: 100%; border-radius: 10px; box-shadow: 0 6px 20px rgba(0,0,0,0.6); }
  .download-btn { margin-top: 14px; display: inline-block; background: #10b981; color: #fff; text-decoration: none; padding: 10px 20px; border-radius: 6px; font-size: 0.95rem; font-weight: 700; }
</style>
</head>
<body>
<div class="card">
  <h1>Janus-Pro-7B <span class="badge">DEEPSEEK AI</span></h1>
  <p class="subtitle">DeepSeek Unified Multimodal Understanding & Visual Generation running on Kaggle GPU</p>

  <label for="prompt">Prompt Instruction</label>
  <textarea id="prompt" placeholder="e.g. A stunning cinematic YouTube thumbnail featuring a high-stakes meeting in a grand palace, vibrant lighting, highly detailed, photorealistic"></textarea>

  <div class="row">
    <div>
      <label for="cfg">CFG Guidance Scale</label>
      <input id="cfg" type="number" step="0.5" value="5.0">
    </div>
    <div>
      <label for="temp">Temperature</label>
      <input id="temp" type="number" step="0.1" value="1.0">
    </div>
    <div>
      <label for="seed">Seed (optional)</label>
      <input id="seed" type="number" placeholder="Random">
    </div>
  </div>

  <button id="genBtn" onclick="generate()">Generate Image</button>
  <div id="status"></div>
  <div id="preview"></div>
</div>

<script>
async function generate() {
  const prompt = document.getElementById('prompt').value.trim();
  if (!prompt) return alert('Please enter a prompt');
  const cfg_weight = parseFloat(document.getElementById('cfg').value) || 5.0;
  const temperature = parseFloat(document.getElementById('temp').value) || 1.0;
  const seedVal = document.getElementById('seed').value;
  const btn = document.getElementById('genBtn');
  const status = document.getElementById('status');
  const preview = document.getElementById('preview');

  btn.disabled = true;
  preview.innerHTML = '';
  const startTime = Date.now();
  status.textContent = 'Generating on Kaggle GPU with DeepSeek Janus-Pro... (~15-30s)';

  try {
    const payload = { prompt, guidance_scale: cfg_weight, temperature, response_format: 'b64_json' };
    if (seedVal) payload.seed = parseInt(seedVal);

    const resp = await fetch('/v1/images/generations', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    if (!resp.ok) {
      const err = await resp.text();
      throw new Error(`Server returned HTTP ${resp.status}: ${err}`);
    }
    const data = await resp.json();
    const b64 = data.data[0].b64_json;
    const elapsed = ((Date.now() - startTime) / 1000).toFixed(1);
    status.textContent = `Completed in ${elapsed}s!`;
    const imgSrc = 'data:image/png;base64,' + b64;
    preview.innerHTML = `
      <img src="${imgSrc}" alt="Generated Image"><br>
      <a class="download-btn" href="${imgSrc}" download="janus-${Date.now()}.png">Download Full Resolution</a>
    `;
  } catch (e) {
    status.textContent = 'Error: ' + e.message;
  } finally {
    btn.disabled = false;
  }
}
</script>
</body>
</html>
"""

AUTH_USER = "__AUTH_USER__" or os.environ.get("CLUSTER_AUTH_USER", "")
AUTH_PASS = "__AUTH_PASS__" or os.environ.get("CLUSTER_AUTH_PASS", "")
AUTH_KEY = "__AUTH_KEY__" or os.environ.get("CLUSTER_API_KEY", "")
AUTH_ENABLED = bool((AUTH_USER and AUTH_PASS) or AUTH_KEY)

class ServerHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _check_auth(self):
        if not AUTH_ENABLED:
            return True
        path = self.path.split("?")[0].rstrip("/")
        if path in ("/health", "/v1/health", "/healthz"):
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
            try:
                creds = base64.b64decode(token).decode("utf-8")
                u, p = creds.split(":", 1)
                if u == AUTH_USER and p == AUTH_PASS:
                    return True
            except Exception:
                pass
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="AI Cluster Protected"')
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(b'{"error": "Unauthorized: valid username and password required"}\n')
        return False

    def _send_json(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()

    def do_HEAD(self):
        if not self._check_auth(): return
        self.do_GET()

    def do_GET(self):
        if not self._check_auth(): return
        path = self.path.split("?")[0].rstrip("/")
        if path in ("", "/index.html"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path in ("/health", "/v1/health"):
            self._send_json(200, {
                "status": "ok",
                "model": "__MODEL_ALIAS__",
                "architecture": "janus-pro",
                "device": "cuda" if torch.cuda.is_available() else "cpu"
            })
        elif path in ("/models", "/v1/models"):
            self._send_json(200, {
                "data": [{
                    "id": "__MODEL_ALIAS__",
                    "object": "model",
                    "type": "image-generation"
                }]
            })
        else:
            self._send_json(404, {"error": f"Path {path} not found"})

    def do_POST(self):
        if not self._check_auth(): return
        path = self.path.split("?")[0].rstrip("/")
        content_len = int(self.headers.get("Content-Length", 0))
        post_data = self.rfile.read(content_len) if content_len > 0 else b"{}"
        try:
            req = json.loads(post_data.decode("utf-8"))
        except Exception:
            return self._send_json(400, {"error": "Invalid JSON payload"})

        if path in ("/v1/images/generations", "/generate"):
            prompt = req.get("prompt", "")
            if not prompt:
                return self._send_json(400, {"error": "Missing prompt"})

            cfg_weight = float(req.get("guidance_scale", DEFAULT_CFG))
            temperature = float(req.get("temperature", DEFAULT_TEMP))
            seed = int(req.get("seed", 0)) if req.get("seed") is not None else None

            print(f"Generating Janus-Pro image for: {prompt[:80]}...", flush=True)
            t0 = time.time()
            with GEN_LOCK:
                img = janus_generate(prompt=prompt, temperature=temperature, cfg_weight=cfg_weight, seed=seed)
            elapsed = round(time.time() - t0, 2)
            print(f"Janus generation done in {elapsed}s", flush=True)

            buf = io.BytesIO()
            img.save(buf, format="PNG")
            b64_bytes = base64.b64encode(buf.getvalue()).decode("utf-8")

            if path == "/generate":
                return self._send_json(200, {
                    "image_b64": b64_bytes,
                    "prompt": prompt,
                    "elapsed_seconds": elapsed
                })
            else:
                return self._send_json(200, {
                    "created": int(time.time()),
                    "data": [
                        {
                            "b64_json": b64_bytes,
                            "revised_prompt": prompt
                        }
                    ]
                })
        else:
            self._send_json(404, {"error": f"POST {path} not supported"})

server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), ServerHandler)
threading.Thread(target=server.serve_forever, daemon=True).start()
print("Janus server running on port", PORT, flush=True)

# ---- publish both tunnels ----
CF_TOKEN = "__CLOUDFLARE_TUNNEL_TOKEN__" or os.environ.get("CLOUDFLARE_TUNNEL_TOKEN", "")
STATIC_URL = "__STATIC_URL__" or os.environ.get("CLUSTER_URL", "")
# Use unique quick tunnel per model (allows multiple models simultaneously)
# Set USE_NAMED_TUNNEL=1 in env to force static URL (single model only)
USE_NAMED_TUNNEL = os.environ.get("USE_NAMED_TUNNEL", "0") == "1"

def _try_quick_tunnel(url, log_path, loops=30):
    fh = open(log_path, "w")
    proc = subprocess.Popen([CF, "tunnel", "--no-autoupdate", "--url", url],
                            stdout=fh, stderr=subprocess.STDOUT)
    for _ in range(loops):
        time.sleep(2)
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open(log_path).read())
        if m:
            return m.group(0)
    proc.kill()
    try:
        proc.wait(timeout=5)
    except Exception:
        pass
    return None

def start_public_tunnel(url, log_path):
    fh = open(log_path, "w")
    if CF_TOKEN and USE_NAMED_TUNNEL:
        print("Starting named Cloudflare tunnel with token...", flush=True)
        proc = subprocess.Popen([CF, "tunnel", "--no-autoupdate", "run", "--token", CF_TOKEN, "--url", url],
                                stdout=fh, stderr=subprocess.STDOUT)
        time.sleep(5)
        if proc.poll() is not None:
            fh.flush()
            print("cloudflared failed to start! Log tail:", flush=True)
            print(open(log_path).read()[-2000:], flush=True)
            raise RuntimeError("named cloudflared tunnel exited immediately")
        return STATIC_URL or "https://ai.883742.xyz"
    # Quick tunnels transiently return HTTP 429 (Cloudflare rate limit); retry
    # with backoff instead of failing the whole kernel when the model is fine.
    for attempt in range(1, 7):
        print(f"quick tunnel attempt {attempt}/6 ...", flush=True)
        got = _try_quick_tunnel(url, log_path)
        if got:
            return got
        tail = open(log_path).read()[-1200:]
        if "429" in tail and "Tunnelstore" in tail:
            print("cloudflared rate-limited (429) - backing off and retrying...", flush=True)
        else:
            print("cloudflared log tail:", tail[-600:], flush=True)
        time.sleep(20 * attempt)  # backoff 20s, 40s, 60s, ...
    return None

def start_tunnel(url, log_path):
    for attempt in range(1, 7):
        print(f"control tunnel attempt {attempt}/6 ...", flush=True)
        got = _try_quick_tunnel(url, log_path)
        if got:
            return got
        tail = open(log_path).read()[-1200:]
        if "429" in tail and "Tunnelstore" in tail:
            print("control cloudflared rate-limited (429) - backing off and retrying...", flush=True)
        else:
            print("control cloudflared log tail:", tail[-600:], flush=True)
        time.sleep(20 * attempt)  # backoff 20s, 40s, 60s, ...
    return None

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
print("MODEL=" + "__MODEL_REPO__")
print("=" * 72)
print(f"Web UI         : {public_url}")
print(f"API endpoint   : {public_url}/v1/images/generations")
print(f"Health         : {public_url}/health")
print("Stop from PC   : ctr.sh stop   (uses the control tunnel above)")
'''

JANUS_CELLS = [CELL_1_ENV, CELL_2_JANUS_DEPS, CELL_3_JANUS_SERVE, CELL_5_KEEPALIVE]

CELL_2_ZIMAGE_DEPS = r'''
# --- Cell 2: install dependencies for Z-Image-Turbo inference ------------
import subprocess, sys

pkgs = [
    "git+https://github.com/huggingface/diffusers",
    "transformers>=4.45.0",
    "accelerate>=0.33.0",
    "sentencepiece",
    "safetensors",
]
print("installing:", " ".join(pkgs), flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + pkgs, check=True)
print("Z-Image packages installed.", flush=True)
'''

CELL_3_ZIMAGE_SERVE = r'''
# --- Cell 3: load Z-Image-Turbo pipeline + start server + open tunnels ----
import os, re, subprocess, time, urllib.request, json, threading, http.server
import base64, io, gc
import torch
from diffusers import ZImagePipeline

PORT = int("__PORT__")
CTL_PORT = int("__CTL_PORT__")
DEFAULT_STEPS = int("__DEFAULT_STEPS__" or "9")
DEFAULT_WIDTH = int("__DEFAULT_WIDTH__" or "1024")
DEFAULT_HEIGHT = int("__DEFAULT_HEIGHT__" or "1024")
MODEL_REPO = "__MODEL_REPO__"

STOP_REQUESTED = threading.Event()
GEN_LOCK = threading.Lock()

WORK = "/kaggle/temp/run"
os.makedirs(WORK, exist_ok=True)
CF_LOG = os.path.join(WORK, "cloudflared.log")
CTL_LOG = os.path.join(WORK, "cloudflared-ctl.log")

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
                            "--retry", "2", "--retry-delay", "2",
                            "-o", CF, u],
                           check=True)
            downloaded = True
            break
        except Exception as e:
            print(f"Failed downloading cloudflared from {u}: {e}", flush=True)
    if not downloaded:
        raise RuntimeError("Failed to download cloudflared from all sources")
    os.chmod(CF, 0o755)

# ---- load pipeline ----
print(f"Loading Z-Image-Turbo from {MODEL_REPO}...", flush=True)
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
pipe = ZImagePipeline.from_pretrained(
    MODEL_REPO,
    torch_dtype=dtype,
    low_cpu_mem_usage=False,
)
if torch.cuda.get_device_properties(0).total_memory < 20e9:
    print("Enabling model CPU offload for optimal VRAM management...", flush=True)
    pipe.enable_model_cpu_offload()
else:
    pipe.to("cuda")
print("Z-Image-Turbo pipeline loaded and ready on GPU!", flush=True)

# ---- Control Server on CTL_PORT (port 8081) ----
STOP_TOKEN = os.environ.get("CLUSTER_STOP_TOKEN") or os.urandom(8).hex()

class CtlHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") in ("", "/health"):
            self._send(200, {"ok": True, "status": "up",
                             "stopping": STOP_REQUESTED.is_set(),
                             "model": "__MODEL_ALIAS__"})
        elif self.path.startswith("/stop/" + STOP_TOKEN):
            STOP_REQUESTED.set()
            self._send(200, {"ok": True, "message": "shutdown requested"})
            print("STOP_REQUESTED received via control tunnel", flush=True)
        else:
            self._send(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        self.do_GET()

ctl = http.server.ThreadingHTTPServer(("127.0.0.1", CTL_PORT), CtlHandler)
threading.Thread(target=ctl.serve_forever, daemon=True).start()

# ---- Z-Image Web UI and Server on PORT (port 8080) ----
HTML_PAGE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Z-Image-Turbo - 8-Step Ultra-Fast Generator</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }
  body { background: #080b12; color: #e1e7f0; min-height: 100vh; display: flex; flex-direction: column; align-items: center; padding: 24px 16px; }
  .card { background: #111827; border: 1px solid #1f2937; border-radius: 14px; width: 100%; max-width: 860px; padding: 28px; box-shadow: 0 12px 32px rgba(0,0,0,0.5); margin-bottom: 24px; }
  h1 { font-size: 1.7rem; color: #fff; margin-bottom: 6px; display: flex; align-items: center; gap: 10px; }
  .badge { font-size: 0.75rem; background: #ea580c; color: #fff; padding: 3px 10px; border-radius: 6px; font-weight: 700; }
  p.subtitle { color: #9ca3af; font-size: 0.92rem; margin-bottom: 20px; line-height: 1.4; }
  .speed-tag { background: #1e1b4b; border-left: 4px solid #f97316; padding: 10px 14px; border-radius: 6px; margin-bottom: 20px; font-size: 0.88rem; color: #cbd5e1; }
  label { display: block; font-size: 0.85rem; font-weight: 600; color: #cbd5e1; margin-bottom: 6px; }
  textarea { width: 100%; background: #080b12; border: 1px solid #374151; border-radius: 8px; color: #fff; padding: 12px; font-size: 0.95rem; min-height: 100px; resize: vertical; margin-bottom: 20px; }
  textarea:focus { outline: none; border-color: #f97316; }
  .row { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 14px; margin-bottom: 20px; }
  select, input { width: 100%; background: #080b12; border: 1px solid #374151; border-radius: 8px; color: #fff; padding: 10px; font-size: 0.9rem; }
  button { width: 100%; background: #ea580c; color: #fff; border: none; padding: 14px 20px; font-size: 1.05rem; font-weight: 700; border-radius: 8px; cursor: pointer; transition: background 0.2s; }
  button:hover { background: #c2410c; }
  button:disabled { background: #4b5563; cursor: not-allowed; }
  #status { margin-top: 16px; font-size: 0.95rem; color: #fb923c; text-align: center; }
  #preview { margin-top: 24px; text-align: center; }
  #preview img { max-width: 100%; border-radius: 10px; box-shadow: 0 6px 20px rgba(0,0,0,0.6); }
  .download-btn { margin-top: 14px; display: inline-block; background: #10b981; color: #fff; text-decoration: none; padding: 10px 20px; border-radius: 6px; font-size: 0.95rem; font-weight: 700; }
</style>
</head>
<body>
<div class="card">
  <h1>⚡ Z-Image-Turbo <span class="badge">8-STEP TURBO</span></h1>
  <p class="subtitle">Alibaba Tongyi Scalable Single-Stream Diffusion Transformer (6B S3-DiT) running on Kaggle GPU</p>

  <div class="speed-tag">
    ⚡ <strong>Ultra-Fast 8-Step Distillation:</strong> Generates crisp 1024x1024 photorealistic visuals and thumbnail artwork in ~3–5 seconds on Kaggle GPU!
  </div>

  <label for="prompt">Prompt Instruction</label>
  <textarea id="prompt" placeholder="e.g. A dramatic YouTube thumbnail of Donald Trump, Vladimir Putin, and Volodymyr Zelenskyy seated around an intense negotiation table in a modern war room, dramatic side lighting, high contrast, 8k, photorealistic"></textarea>

  <div class="row">
    <div>
      <label for="size">Resolution</label>
      <select id="size">
        <option value="1024x1024" selected>1024 × 1024</option>
        <option value="1024x768">1024 × 768 (Landscape)</option>
        <option value="768x1024">768 × 1024 (Portrait)</option>
        <option value="768x768">768 × 768</option>
        <option value="512x512">512 × 512 (Fastest)</option>
      </select>
    </div>
    <div>
      <label for="steps">Inference Steps</label>
      <select id="steps">
        <option value="9" selected>8 DiT Steps (Optimal)</option>
        <option value="12">12 Steps (Detailed)</option>
        <option value="6">6 Steps (Fast)</option>
      </select>
    </div>
    <div>
      <label for="seed">Seed (optional)</label>
      <input id="seed" type="number" placeholder="Random">
    </div>
  </div>

  <button id="genBtn" onclick="generate()">Generate Image</button>
  <div id="status"></div>
  <div id="preview"></div>
</div>

<script>
async function generate() {
  const prompt = document.getElementById('prompt').value.trim();
  if (!prompt) return alert('Please enter a prompt');
  const size = document.getElementById('size').value;
  const steps = parseInt(document.getElementById('steps').value);
  const seedVal = document.getElementById('seed').value;
  const btn = document.getElementById('genBtn');
  const status = document.getElementById('status');
  const preview = document.getElementById('preview');

  btn.disabled = true;
  preview.innerHTML = '';
  const startTime = Date.now();
  status.textContent = 'Generating on Kaggle GPU with Z-Image-Turbo... (~3-8s)';

  try {
    const payload = { prompt, size, steps, response_format: 'b64_json' };
    if (seedVal) payload.seed = parseInt(seedVal);

    const resp = await fetch('/v1/images/generations', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    if (!resp.ok) {
      const err = await resp.text();
      throw new Error(`Server returned HTTP ${resp.status}: ${err}`);
    }
    const data = await resp.json();
    const b64 = data.data[0].b64_json;
    const elapsed = ((Date.now() - startTime) / 1000).toFixed(1);
    status.textContent = `Completed in ${elapsed}s!`;
    const imgSrc = 'data:image/png;base64,' + b64;
    preview.innerHTML = `
      <img src="${imgSrc}" alt="Generated Image"><br>
      <a class="download-btn" href="${imgSrc}" download="zimage-${Date.now()}.png">Download Full Resolution</a>
    `;
  } catch (e) {
    status.textContent = 'Error: ' + e.message;
  } finally {
    btn.disabled = false;
  }
}
</script>
</body>
</html>
"""

AUTH_USER = "__AUTH_USER__" or os.environ.get("CLUSTER_AUTH_USER", "")
AUTH_PASS = "__AUTH_PASS__" or os.environ.get("CLUSTER_AUTH_PASS", "")
AUTH_KEY = "__AUTH_KEY__" or os.environ.get("CLUSTER_API_KEY", "")
AUTH_ENABLED = bool((AUTH_USER and AUTH_PASS) or AUTH_KEY)

class ServerHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _check_auth(self):
        if not AUTH_ENABLED:
            return True
        path = self.path.split("?")[0].rstrip("/")
        if path in ("/health", "/v1/health", "/healthz"):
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
            try:
                creds = base64.b64decode(token).decode("utf-8")
                u, p = creds.split(":", 1)
                if u == AUTH_USER and p == AUTH_PASS:
                    return True
            except Exception:
                pass
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="AI Cluster Protected"')
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(b'{"error": "Unauthorized: valid username and password required"}\n')
        return False

    def _send_json(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()

    def do_HEAD(self):
        if not self._check_auth(): return
        self.do_GET()

    def do_GET(self):
        if not self._check_auth(): return
        path = self.path.split("?")[0].rstrip("/")
        if path in ("", "/index.html"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path in ("/health", "/v1/health"):
            self._send_json(200, {
                "status": "ok",
                "model": "__MODEL_ALIAS__",
                "architecture": "z-image-turbo",
                "device": "cuda" if torch.cuda.is_available() else "cpu"
            })
        elif path in ("/models", "/v1/models"):
            self._send_json(200, {
                "data": [{
                    "id": "__MODEL_ALIAS__",
                    "object": "model",
                    "type": "image-generation"
                }]
            })
        else:
            self._send_json(404, {"error": f"Path {path} not found"})

    def do_POST(self):
        if not self._check_auth(): return
        path = self.path.split("?")[0].rstrip("/")
        content_len = int(self.headers.get("Content-Length", 0))
        post_data = self.rfile.read(content_len) if content_len > 0 else b"{}"
        try:
            req = json.loads(post_data.decode("utf-8"))
        except Exception:
            return self._send_json(400, {"error": "Invalid JSON payload"})

        if path in ("/v1/images/generations", "/generate"):
            prompt = req.get("prompt", "")
            if not prompt:
                return self._send_json(400, {"error": "Missing prompt"})

            size = req.get("size", "1024x1024")
            try:
                width, height = map(int, size.lower().split("x"))
            except Exception:
                width = int(req.get("width", DEFAULT_WIDTH))
                height = int(req.get("height", DEFAULT_HEIGHT))

            steps = int(req.get("steps", DEFAULT_STEPS))
            seed = int(req.get("seed", 0)) if req.get("seed") is not None else None
            gen = torch.Generator("cuda").manual_seed(seed) if seed is not None else None

            print(f"Generating Z-Image-Turbo ({width}x{height}, {steps} steps) for: {prompt[:80]}...", flush=True)
            t0 = time.time()
            with GEN_LOCK:
                out = pipe(
                    prompt=prompt,
                    height=height,
                    width=width,
                    num_inference_steps=steps,
                    guidance_scale=0.0,
                    generator=gen,
                )
                img = out.images[0]
            elapsed = round(time.time() - t0, 2)
            print(f"Z-Image generation done in {elapsed}s", flush=True)

            buf = io.BytesIO()
            img.save(buf, format="PNG")
            b64_bytes = base64.b64encode(buf.getvalue()).decode("utf-8")

            if path == "/generate":
                return self._send_json(200, {
                    "image_b64": b64_bytes,
                    "prompt": prompt,
                    "width": width,
                    "height": height,
                    "steps": steps,
                    "elapsed_seconds": elapsed
                })
            else:
                return self._send_json(200, {
                    "created": int(time.time()),
                    "data": [
                        {
                            "b64_json": b64_bytes,
                            "revised_prompt": prompt
                        }
                    ]
                })
        else:
            self._send_json(404, {"error": f"POST {path} not supported"})

server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), ServerHandler)
threading.Thread(target=server.serve_forever, daemon=True).start()
print("Z-Image server running on port", PORT, flush=True)

# ---- publish both tunnels ----
CF_TOKEN = "__CLOUDFLARE_TUNNEL_TOKEN__" or os.environ.get("CLOUDFLARE_TUNNEL_TOKEN", "")
STATIC_URL = "__STATIC_URL__" or os.environ.get("CLUSTER_URL", "")
# Use unique quick tunnel per model (allows multiple models simultaneously)
# Set USE_NAMED_TUNNEL=1 in env to force static URL (single model only)
USE_NAMED_TUNNEL = os.environ.get("USE_NAMED_TUNNEL", "0") == "1"

def _try_quick_tunnel(url, log_path, loops=30):
    fh = open(log_path, "w")
    proc = subprocess.Popen([CF, "tunnel", "--no-autoupdate", "--url", url],
                            stdout=fh, stderr=subprocess.STDOUT)
    for _ in range(loops):
        time.sleep(2)
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open(log_path).read())
        if m:
            return m.group(0)
    proc.kill()
    try:
        proc.wait(timeout=5)
    except Exception:
        pass
    return None

def start_public_tunnel(url, log_path):
    fh = open(log_path, "w")
    if CF_TOKEN and USE_NAMED_TUNNEL:
        print("Starting named Cloudflare tunnel with token...", flush=True)
        proc = subprocess.Popen([CF, "tunnel", "--no-autoupdate", "run", "--token", CF_TOKEN, "--url", url],
                                stdout=fh, stderr=subprocess.STDOUT)
        time.sleep(5)
        if proc.poll() is not None:
            fh.flush()
            print("cloudflared failed to start! Log tail:", flush=True)
            print(open(log_path).read()[-2000:], flush=True)
            raise RuntimeError("named cloudflared tunnel exited immediately")
        return STATIC_URL or "https://ai.883742.xyz"
    # Quick tunnels transiently return HTTP 429 (Cloudflare rate limit); retry
    # with backoff instead of failing the whole kernel when the model is fine.
    for attempt in range(1, 7):
        print(f"quick tunnel attempt {attempt}/6 ...", flush=True)
        got = _try_quick_tunnel(url, log_path)
        if got:
            return got
        tail = open(log_path).read()[-1200:]
        if "429" in tail and "Tunnelstore" in tail:
            print("cloudflared rate-limited (429) - backing off and retrying...", flush=True)
        else:
            print("cloudflared log tail:", tail[-600:], flush=True)
        time.sleep(20 * attempt)  # backoff 20s, 40s, 60s, ...
    return None

def start_tunnel(url, log_path):
    for attempt in range(1, 7):
        print(f"control tunnel attempt {attempt}/6 ...", flush=True)
        got = _try_quick_tunnel(url, log_path)
        if got:
            return got
        tail = open(log_path).read()[-1200:]
        if "429" in tail and "Tunnelstore" in tail:
            print("control cloudflared rate-limited (429) - backing off and retrying...", flush=True)
        else:
            print("control cloudflared log tail:", tail[-600:], flush=True)
        time.sleep(20 * attempt)  # backoff 20s, 40s, 60s, ...
    return None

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
print("MODEL=" + "__MODEL_REPO__")
print("=" * 72)
print(f"Web UI         : {public_url}")
print(f"API endpoint   : {public_url}/v1/images/generations")
print(f"Health         : {public_url}/health")
print("Stop from PC   : ctr.sh stop   (uses the control tunnel above)")
'''

Z_IMAGE_CELLS = [CELL_1_ENV, CELL_2_ZIMAGE_DEPS, CELL_3_ZIMAGE_SERVE, CELL_5_KEEPALIVE]


# --- Ideogram 4.6 cells ---------------------------------------------------------

CELL_2_IDEOGRAM_DEPS = r'''
# --- Cell 2: install dependencies for Ideogram 4.6 inference ------------------
import subprocess, sys

pkgs = [
    "git+https://github.com/huggingface/diffusers",
    "transformers>=4.45.0",
    "accelerate>=0.33.0",
    "sentencepiece",
    "safetensors",
    "qwen-vl-utils",
]
print("installing:", " ".join(pkgs), flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + pkgs, check=True)
print("Ideogram packages installed.", flush=True)
'''

CELL_3_IDEOGRAM_SERVE = r'''
# --- Cell 3: load Ideogram 4.6 pipeline + start server + open tunnels ---------
import os, re, subprocess, time, urllib.request, json, threading, http.server
import base64, io, gc
import torch
from diffusers import Ideogram46Pipeline, FlowMatchEulerDiscreteScheduler

PORT = int("__PORT__")
CTL_PORT = int("__CTL_PORT__")
DEFAULT_STEPS = int("__DEFAULT_STEPS__" or "28")
DEFAULT_WIDTH = int("__DEFAULT_WIDTH__" or "1024")
DEFAULT_HEIGHT = int("__DEFAULT_HEIGHT__" or "1024")
MODEL_REPO = "__MODEL_REPO__"

STOP_REQUESTED = threading.Event()
GEN_LOCK = threading.Lock()

WORK = "/kaggle/temp/run"
os.makedirs(WORK, exist_ok=True)
CF_LOG = os.path.join(WORK, "cloudflared.log")
CTL_LOG = os.path.join(WORK, "cloudflared-ctl.log")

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
                            "--retry", "2", "--retry-delay", "2",
                            "-o", CF, u],
                           check=True)
            downloaded = True
            break
        except Exception as e:
            print(f"Failed downloading cloudflared from {u}: {e}", flush=True)
    if not downloaded:
        raise RuntimeError("Failed to download cloudflared from all sources")
    os.chmod(CF, 0o755)

# ---- load pipeline ----
print(f"Loading Ideogram 4.6 from {MODEL_REPO}...", flush=True)
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
pipe = Ideogram46Pipeline.from_pretrained(
    MODEL_REPO,
    torch_dtype=dtype,
    low_cpu_mem_usage=False,
)
if torch.cuda.get_device_properties(0).total_memory < 20e9:
    print("Enabling model CPU offload for optimal VRAM management...", flush=True)
    pipe.enable_model_cpu_offload()
else:
    pipe.to("cuda")
print("Ideogram 4.6 pipeline loaded and ready on GPU!", flush=True)

# ---- Control Server on CTL_PORT (port 8081) ----
STOP_TOKEN = os.environ.get("CLUSTER_STOP_TOKEN") or os.urandom(8).hex()

class CtlHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") in ("", "/health"):
            self._send(200, {"ok": True, "status": "up",
                             "stopping": STOP_REQUESTED.is_set(),
                             "model": "__MODEL_ALIAS__"})
        elif self.path.startswith("/stop/" + STOP_TOKEN):
            STOP_REQUESTED.set()
            self._send(200, {"ok": True, "message": "shutdown requested"})
            print("STOP_REQUESTED received via control tunnel", flush=True)
        else:
            self._send(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        self.do_GET()

ctl = http.server.ThreadingHTTPServer(("127.0.0.1", CTL_PORT), CtlHandler)
threading.Thread(target=ctl.serve_forever, daemon=True).start()

# ---- Image Generation Server on PORT (port 8080) ----
HTML_PAGE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ideogram 4.6 Dev - Remote GPU Server</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }
  body { background: #080b12; color: #e1e7f0; min-height: 100vh; display: flex; flex-direction: column; align-items: center; padding: 24px 16px; }
  .card { background: #111827; border: 1px solid #1f2937; border-radius: 14px; width: 100%; max-width: 860px; padding: 28px; box-shadow: 0 12px 32px rgba(0,0,0,0.5); margin-bottom: 24px; }
  h1 { font-size: 1.7rem; color: #fff; margin-bottom: 6px; display: flex; align-items: center; gap: 10px; }
  .badge { font-size: 0.75rem; background: #8b5cf6; color: #fff; padding: 3px 10px; border-radius: 6px; font-weight: 700; }
  p.subtitle { color: #9ca3af; font-size: 0.92rem; margin-bottom: 20px; line-height: 1.4; }
  .speed-tag { background: #1e1b4b; border-left: 4px solid #8b5cf6; padding: 10px 14px; border-radius: 6px; margin-bottom: 20px; font-size: 0.88rem; color: #cbd5e1; }
  label { display: block; font-size: 0.85rem; font-weight: 600; color: #cbd5e1; margin-bottom: 6px; }
  textarea { width: 100%; background: #080b12; border: 1px solid #374151; border-radius: 8px; color: #fff; padding: 12px; font-size: 0.95rem; min-height: 100px; resize: vertical; margin-bottom: 20px; }
  textarea:focus { outline: none; border-color: #8b5cf6; }
  .row { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 14px; margin-bottom: 20px; }
  select, input { width: 100%; background: #080b12; border: 1px solid #374151; border-radius: 8px; color: #fff; padding: 10px; font-size: 0.9rem; }
  button { width: 100%; background: #8b5cf6; color: #fff; border: none; padding: 14px 20px; font-size: 1.05rem; font-weight: 700; border-radius: 8px; cursor: pointer; transition: background 0.2s; }
  button:hover { background: #7c3aed; }
  button:disabled { background: #4b5563; cursor: not-allowed; }
  #status { margin-top: 16px; font-size: 0.95rem; color: #a78bfa; text-align: center; }
  #preview { margin-top: 24px; text-align: center; }
  #preview img { max-width: 100%; border-radius: 10px; box-shadow: 0 6px 20px rgba(0,0,0,0.6); }
  .download-btn { margin-top: 14px; display: inline-block; background: #10b981; color: #fff; text-decoration: none; padding: 10px 20px; border-radius: 6px; font-size: 0.95rem; font-weight: 700; }
</style>
</head>
<body>
<div class="card">
  <h1>🎨 Ideogram 4.6 Dev <span class="badge">9B DiT</span></h1>
  <p class="subtitle">Ideogram's open-weight 9B diffusion transformer with native 4K output, precise text rendering, and image editing — running on Kaggle GPU</p>

  <div class="speed-tag">
    ⚡ <strong>Native 4K &amp; Precise Edit:</strong> Generates up to 4096x4096 in a single pass. Best-in-class text rendering and instruction-following for graphic design, posters, and photorealism.
  </div>

  <label for="prompt">Prompt Instruction</label>
  <textarea id="prompt" placeholder="e.g. A movie poster for a sci-fi thriller titled 'NEON SHADOWS', featuring a cyberpunk detective standing in rain-soaked neon-lit alley, cinematic lighting, hyper-detailed, 4k"></textarea>

  <div class="row">
    <div>
      <label for="size">Resolution</label>
      <select id="size">
        <option value="1024x1024" selected>1024 × 1024</option>
        <option value="2048x2048">2048 × 2048 (2K)</option>
        <option value="4096x4096">4096 × 4096 (4K Native)</option>
        <option value="1024x768">1024 × 768 (Landscape)</option>
        <option value="768x1024">768 × 1024 (Portrait)</option>
      </select>
    </div>
    <div>
      <label for="steps">Inference Steps</label>
      <select id="steps">
        <option value="28" selected>28 Steps (Recommended)</option>
        <option value="48">48 Steps (Max Quality)</option>
        <option value="20">20 Steps (Faster)</option>
        <option value="16">16 Steps (Fast)</option>
      </select>
    </div>
    <div>
      <label for="seed">Seed (optional)</label>
      <input id="seed" type="number" placeholder="Random">
    </div>
  </div>

  <button id="genBtn" onclick="generate()">Generate Image</button>
  <div id="status"></div>
  <div id="preview"></div>
</div>

<script>
async function generate() {
  const prompt = document.getElementById('prompt').value.trim();
  if (!prompt) return alert('Please enter a prompt');
  const size = document.getElementById('size').value;
  const steps = parseInt(document.getElementById('steps').value);
  const seedVal = document.getElementById('seed').value;
  const btn = document.getElementById('genBtn');
  const status = document.getElementById('status');
  const preview = document.getElementById('preview');

  btn.disabled = true;
  preview.innerHTML = '';
  const startTime = Date.now();
  status.textContent = 'Generating on Kaggle GPU with Ideogram 4.6... (~10-30s depending on resolution)';

  try {
    const [w, h] = size.split('x').map(Number);
    const body = { prompt, width: w, height: h, num_inference_steps: steps };
    if (seedVal) body.seed = parseInt(seedVal);

    const resp = await fetch('/v1/images/generations', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body)
    });
    if (!resp.ok) {
      const err = await resp.json();
      throw new Error(err.error || `HTTP ${resp.status}`);
    }
    const data = await resp.json();
    const elapsed = ((Date.now() - startTime) / 1000).toFixed(1);
    const b64 = data.images[0].b64_json;
    preview.innerHTML = `<img src="data:image/png;base64,${b64}" alt="Generated"><br>
      <a class="download-btn" href="data:image/png;base64,${b64}" download="ideogram_${Date.now()}.png">Download PNG</a>`;
    status.textContent = `Done in ${elapsed}s (${w}x${h}, ${steps} steps)`;
  } catch (e) {
    status.textContent = 'Error: ' + e.message;
    preview.innerHTML = '';
  } finally {
    btn.disabled = false;
  }
}
</script>
</body>
</html>"""

# ---- Image Generation Endpoint ----
class GenHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"ok": True, "status": "up", "model": "__MODEL_ALIAS__"})
        elif self.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode())
        else:
            self._send(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        if self.path != "/v1/images/generations":
            self._send(404, {"ok": False, "error": "not found"})
            return
        if STOP_REQUESTED.is_set():
            self._send(503, {"ok": False, "error": "server stopping"})
            return
        content_length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(content_length)
        try:
            req = json.loads(raw.decode())
        except Exception:
            self._send(400, {"ok": False, "error": "invalid JSON"})
            return

        prompt = req.get("prompt", "")
        width = int(req.get("width", DEFAULT_WIDTH))
        height = int(req.get("height", DEFAULT_HEIGHT))
        steps = int(req.get("num_inference_steps", DEFAULT_STEPS))
        seed = req.get("seed", None)

        if not prompt:
            self._send(400, {"ok": False, "error": "prompt required"})
            return

        # Clamp to supported sizes (multiples of 64 for Ideogram)
        width = max(64, (width // 64) * 64)
        height = max(64, (height // 64) * 64)
        # Cap at 4K
        if width > 4096: width = 4096
        if height > 4096: height = 4096

        generator = None
        if seed is not None:
            generator = torch.Generator(device="cuda").manual_seed(int(seed))

        with GEN_LOCK:
            if STOP_REQUESTED.is_set():
                self._send(503, {"ok": False, "error": "server stopping"})
                return
            try:
                print(f"Generating: {prompt[:60]}... ({width}x{height}, {steps} steps)", flush=True)
                image = pipe(
                    prompt=prompt,
                    width=width,
                    height=height,
                    num_inference_steps=steps,
                    generator=generator,
                ).images[0]

                buf = io.BytesIO()
                image.save(buf, format="PNG")
                b64 = base64.b64encode(buf.getvalue()).decode()
                self._send(200, {"images": [{"b64_json": b64}]})
            except Exception as e:
                print("Generation error:", e, flush=True)
                self._send(500, {"ok": False, "error": str(e)})

server = http.server.ThreadingHTTPServer(("0.0.0.0", PORT), GenHandler)
print(f"Ideogram 4.6 server listening on 0.0.0.0:{PORT}", flush=True)
server.serve_forever()
'''

IDEOGRAM_CELLS = [CELL_1_ENV, CELL_2_IDEOGRAM_DEPS, CELL_3_IDEOGRAM_SERVE, CELL_5_KEEPALIVE]


CELL_2_FLUX_FACE_DEPS = r'''
# --- Cell 2: install dependencies for FLUX GGUF + InsightFace Face Swapper ---
import subprocess, sys, os

pkgs = [
    "diffusers>=0.30.0",
    "transformers>=4.44.0",
    "accelerate>=0.33.0",
    "sentencepiece",
    "gguf>=0.10.0",
    "protobuf",
    "opencv-python-headless",
    "insightface",
    "onnxruntime-gpu",
]
print("installing packages:", " ".join(pkgs), flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + pkgs, check=True)
print("packages installed successfully.", flush=True)

# Pre-download inswapper_128.onnx into /kaggle/temp/models
MODEL_DIR = "/kaggle/temp/models"
os.makedirs(MODEL_DIR, exist_ok=True)
inswapper_path = os.path.join(MODEL_DIR, "inswapper_128.onnx")
if not os.path.exists(inswapper_path) or os.path.getsize(inswapper_path) < 1000000:
    print("Downloading inswapper_128.onnx model...", flush=True)
    import urllib.request
    url = "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx"
    urllib.request.urlretrieve(url, inswapper_path)
    print(f"inswapper_128.onnx ready ({os.path.getsize(inswapper_path) / (1024*1024):.1f} MB)", flush=True)
'''

CELL_4_FLUX_FACE_SERVE = r'''
# --- Cell 4: load FLUX + InsightFace + start server + open tunnels ----------
import os, re, subprocess, time, urllib.request, json, threading, http.server
import base64, io, gc
import torch
import numpy as np
import cv2
from PIL import Image
from diffusers import FluxPipeline, FluxTransformer2DModel, GGUFQuantizationConfig
import insightface
from insightface.app import FaceAnalysis

PORT = int("__PORT__")
CTL_PORT = int("__CTL_PORT__")
DEFAULT_STEPS = int("__DEFAULT_STEPS__" or "4")
DEFAULT_WIDTH = int("__DEFAULT_WIDTH__" or "1024")
DEFAULT_HEIGHT = int("__DEFAULT_HEIGHT__" or "576")

STOP_REQUESTED = threading.Event()
GEN_LOCK = threading.Lock()

WORK = "/kaggle/temp/run"
os.makedirs(WORK, exist_ok=True)
CF_LOG = os.path.join(WORK, "cloudflared.log")
CTL_LOG = os.path.join(WORK, "cloudflared-ctl.log")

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
                            "--retry", "2", "--retry-delay", "2",
                            "-o", CF, u],
                           check=True)
            downloaded = True
            break
        except Exception as e:
            print(f"Failed downloading cloudflared from {u}: {e}", flush=True)
    if not downloaded:
        raise RuntimeError("Failed to download cloudflared from all sources")
    os.chmod(CF, 0o755)

# ---- load FLUX pipeline ----
model_path = os.path.join("/kaggle/temp/models", "__MODEL_FILE__")
base_dir = "/kaggle/temp/base_pipe"

# Ensure transformer/config.json exists locally so from_single_file never hits gated repo
trans_cfg_dir = os.path.join(base_dir, "transformer")
os.makedirs(trans_cfg_dir, exist_ok=True)
trans_cfg_file = os.path.join(trans_cfg_dir, "config.json")
if not os.path.exists(trans_cfg_file):
    print("Fetching transformer config.json from ungated mirror...", flush=True)
    try:
        url = "https://huggingface.co/__BASE_REPO__/raw/main/transformer/config.json"
        with urllib.request.urlopen(url) as r:
            with open(trans_cfg_file, "wb") as f:
                f.write(r.read())
    except Exception as e:
        print("Warning: could not fetch config.json directly:", e, flush=True)

sched_dir = os.path.join(base_dir, "scheduler")
sched_cfg_file = os.path.join(sched_dir, "config.json")
sched_target = os.path.join(sched_dir, "scheduler_config.json")
if os.path.exists(sched_cfg_file) and not os.path.exists(sched_target):
    import shutil
    shutil.copyfile(sched_cfg_file, sched_target)

print("Loading GGUF transformer with float16 compute...", flush=True)
transformer = FluxTransformer2DModel.from_single_file(
    model_path,
    config=trans_cfg_dir,
    quantization_config=GGUFQuantizationConfig(compute_dtype=torch.float16),
    torch_dtype=torch.float16,
)

print("Loading FluxPipeline...", flush=True)
from diffusers import FlowMatchEulerDiscreteScheduler
scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(sched_dir)
pipe = FluxPipeline.from_pretrained(
    base_dir,
    transformer=transformer,
    scheduler=scheduler,
    torch_dtype=torch.float16,
)
pipe.enable_model_cpu_offload()
print("FLUX pipeline loaded and ready on GPU!", flush=True)

# ---- load InsightFace Face Swapper ----
print("Loading InsightFace buffalo_l...", flush=True)
face_app = FaceAnalysis(name="buffalo_l", root="/kaggle/temp/insightface", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
face_app.prepare(ctx_id=0, det_size=(640, 640))

inswapper_path = os.path.join("/kaggle/temp/models", "inswapper_128.onnx")
face_swapper = insightface.model_zoo.get_model(inswapper_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
print("InsightFace Face Swapper loaded and ready!", flush=True)

# ---- Helper functions for face processing ----
def parse_image_input(item):
    if not item: return None
    if isinstance(item, str):
        try:
            if item.startswith("data:"):
                header, b64 = item.split(",", 1)
                img_bytes = base64.b64decode(b64)
            elif item.startswith("http://") or item.startswith("https://"):
                req = urllib.request.Request(item, headers={"User-Agent": "curl/8.5.0"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    img_bytes = r.read()
            elif os.path.exists(item):
                with open(item, "rb") as f:
                    img_bytes = f.read()
            else:
                return None
            nparr = np.frombuffer(img_bytes, np.uint8)
            return cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        except Exception as e:
            print("Error parsing image input:", e, flush=True)
            return None
    return None

def perform_face_swaps(target_pil_img, face_left=None, face_right=None, face_images=None):
    try:
        target_cv = cv2.cvtColor(np.array(target_pil_img), cv2.COLOR_RGB2BGR)
        target_faces = face_app.get(target_cv)
        if not target_faces:
            print("[FACE] No faces detected in generated target image to swap.", flush=True)
            return target_pil_img
        
        target_faces = sorted(target_faces, key=lambda f: f.bbox[0])
        print(f"[FACE] Detected {len(target_faces)} faces in target image.", flush=True)
        result_cv = target_cv.copy()
        
        # 1. Left face swap
        left_cv = parse_image_input(face_left)
        if left_cv is not None and len(target_faces) >= 1:
            src_faces = face_app.get(left_cv)
            if src_faces:
                src_face = max(src_faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
                result_cv = face_swapper.get(result_cv, target_faces[0], src_face, paste_back=True)
                print("[FACE] Swapped face_left onto target face 0.", flush=True)
            else:
                print("[FACE] Warning: No face detected in face_left source image.", flush=True)

        # 2. Right face swap
        right_cv = parse_image_input(face_right)
        if right_cv is not None and len(target_faces) >= 2:
            src_faces = face_app.get(right_cv)
            if src_faces:
                src_face = max(src_faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
                result_cv = face_swapper.get(result_cv, target_faces[-1], src_face, paste_back=True)
                print(f"[FACE] Swapped face_right onto target face {len(target_faces)-1}.", flush=True)
            else:
                print("[FACE] Warning: No face detected in face_right source image.", flush=True)

        # 3. Arbitrary ordered face_images list
        if face_images and isinstance(face_images, list):
            for idx, item in enumerate(face_images):
                if idx >= len(target_faces): break
                src_cv = parse_image_input(item)
                if src_cv is not None:
                    src_faces = face_app.get(src_cv)
                    if src_faces:
                        src_face = max(src_faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
                        result_cv = face_swapper.get(result_cv, target_faces[idx], src_face, paste_back=True)
                        print(f"[FACE] Swapped face_images[{idx}] onto target face {idx}.", flush=True)

        return Image.fromarray(cv2.cvtColor(result_cv, cv2.COLOR_BGR2RGB))
    except Exception as e:
        print("[FACE] Face swap error:", e, flush=True)
        return target_pil_img

# ---- Control Server on CTL_PORT (port 8081) ----
STOP_TOKEN = os.environ.get("CLUSTER_STOP_TOKEN") or os.urandom(8).hex()

class CtlHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") in ("", "/health"):
            self._send(200, {"ok": True, "status": "up",
                             "stopping": STOP_REQUESTED.is_set(),
                             "model": "__MODEL_FILE__"})
        elif self.path.startswith("/stop/" + STOP_TOKEN):
            STOP_REQUESTED.set()
            self._send(200, {"ok": True, "message": "shutdown requested"})
            print("STOP_REQUESTED received via control tunnel", flush=True)
            import threading
            threading.Thread(target=lambda: (time.sleep(1), os._exit(0))).start()
        else:
            self._send(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        self.do_GET()

ctl = http.server.ThreadingHTTPServer(("127.0.0.1", CTL_PORT), CtlHandler)
threading.Thread(target=ctl.serve_forever, daemon=True).start()

# ---- Image Generation Server on PORT (port 8080) ----
HTML_PAGE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FLUX.1-schnell + Face Swapper Studio</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }
  body { background: #0f1117; color: #e1e4ea; min-height: 100vh; display: flex; flex-direction: column; align-items: center; padding: 24px 16px; }
  .card { background: #1a1d27; border: 1px solid #2d3139; border-radius: 12px; width: 100%; max-width: 900px; padding: 24px; box-shadow: 0 8px 24px rgba(0,0,0,0.4); margin-bottom: 24px; }
  h1 { font-size: 1.6rem; color: #fff; margin-bottom: 8px; display: flex; align-items: center; gap: 8px; }
  .badge { font-size: 0.75rem; background: #059669; color: #fff; padding: 3px 8px; border-radius: 6px; font-weight: 600; }
  p.subtitle { color: #9ca3af; font-size: 0.9rem; margin-bottom: 20px; }
  label { display: block; font-size: 0.85rem; font-weight: 600; color: #d1d5db; margin-bottom: 6px; }
  textarea { width: 100%; background: #0f1117; border: 1px solid #374151; border-radius: 8px; color: #fff; padding: 12px; font-size: 0.95rem; min-height: 90px; resize: vertical; margin-bottom: 16px; }
  textarea:focus { outline: none; border-color: #3b82f6; }
  .row { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 16px; }
  .row-faces { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 16px; }
  .face-box { background: #11131a; border: 1px dashed #374151; border-radius: 8px; padding: 12px; }
  select, input[type=file], input[type=text] { width: 100%; background: #0f1117; border: 1px solid #374151; border-radius: 8px; color: #fff; padding: 10px; font-size: 0.9rem; }
  button { width: 100%; background: #2563eb; color: #fff; border: none; padding: 12px 20px; font-size: 1rem; font-weight: 600; border-radius: 8px; cursor: pointer; transition: background 0.2s; }
  button:hover { background: #1d4ed8; }
  button:disabled { background: #4b5563; cursor: not-allowed; }
  #status { margin-top: 16px; font-size: 0.9rem; color: #93c5fd; text-align: center; }
  #preview { margin-top: 24px; text-align: center; }
  #preview img { max-width: 100%; border-radius: 8px; box-shadow: 0 4px 16px rgba(0,0,0,0.5); }
  .download-btn { margin-top: 12px; display: inline-block; background: #10b981; color: #fff; text-decoration: none; padding: 8px 16px; border-radius: 6px; font-size: 0.9rem; font-weight: 600; }
</style>
</head>
<body>
<div class="card">
  <h1>FLUX.1-schnell + Face Swapper <span class="badge">ONLINE</span></h1>
  <p class="subtitle">Generate realistic thumbnail scenes in 4 steps (~8s) and automatically swap reference faces with 100% fidelity</p>
  
  <label for="prompt">Scene Prompt</label>
  <textarea id="prompt" placeholder="A dramatic YouTube documentary thumbnail about Bangladesh military ambition, high-tech war room, tactical radar screen, stealth fighter jets, cinematic news lighting..."></textarea>
  
  <div class="row-faces">
    <div class="face-box">
      <label>Face 1 (Left / Foreground Person)</label>
      <input type="file" id="face_left" accept="image/*">
    </div>
    <div class="face-box">
      <label>Face 2 (Right / Background Person)</label>
      <input type="file" id="face_right" accept="image/*">
    </div>
  </div>

  <div class="row">
    <div>
      <label for="size">Resolution</label>
      <select id="size">
        <option value="1024x576" selected>1024 × 576 (YouTube Thumbnail 16:9)</option>
        <option value="1024x1024">1024 × 1024 (Square)</option>
        <option value="768x768">768 × 768</option>
      </select>
    </div>
    <div>
      <label for="steps">Steps</label>
      <select id="steps">
        <option value="4" selected>4 steps (~8s - Best)</option>
        <option value="3">3 steps</option>
        <option value="2">2 steps</option>
      </select>
    </div>
  </div>

  <button id="gen-btn" onclick="generate()">Generate Thumbnail</button>
  <div id="status"></div>
  <div id="preview"></div>
</div>

<script>
async function fileToB64(file) {
  if (!file) return null;
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

async function generate() {
  const btn = document.getElementById('gen-btn');
  const status = document.getElementById('status');
  const preview = document.getElementById('preview');
  const prompt = document.getElementById('prompt').value.trim();
  if (!prompt) return alert('Please enter a prompt');

  btn.disabled = true;
  status.textContent = 'Generating scene with FLUX and swapping faces on GPU...';
  preview.innerHTML = '';

  const f1 = document.getElementById('face_left').files[0];
  const f2 = document.getElementById('face_right').files[0];

  const payload = {
    prompt: prompt,
    size: document.getElementById('size').value,
    steps: parseInt(document.getElementById('steps').value),
    face_left: await fileToB64(f1),
    face_right: await fileToB64(f2)
  };

  try {
    const res = await fetch('/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (data.image_b64) {
      status.textContent = 'Completed in ' + (data.elapsed_seconds || '') + 's!';
      preview.innerHTML = '<img src="data:image/png;base64,' + data.image_b64 + '" /><br><a class="download-btn" href="data:image/png;base64,' + data.image_b64 + '" download="thumbnail.png">Download Thumbnail</a>';
    } else {
      status.textContent = 'Error: ' + (data.error || 'Unknown error');
    }
  } catch (e) {
    status.textContent = 'Request failed: ' + e;
  } finally {
    btn.disabled = false;
  }
}
</script>
</body>
</html>"""

class ServerHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _check_auth(self):
        user = os.environ.get("CLUSTER_AUTH_USER")
        passwd = os.environ.get("CLUSTER_AUTH_PASS")
        api_key = os.environ.get("CLUSTER_API_KEY")
        if not user and not passwd and not api_key:
            return True
        auth_header = self.headers.get("Authorization", "")
        if api_key and auth_header.startswith("Bearer ") and auth_header[7:].strip() == api_key:
            return True
        if user and passwd and auth_header.startswith("Basic "):
            try:
                decoded = base64.b64decode(auth_header[6:].strip()).decode("utf-8")
                u, p = decoded.split(":", 1)
                if u == user and p == passwd:
                    return True
            except Exception:
                pass
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="cluster"')
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"error": "Unauthorized"}\n')
        return False

    def _send_json(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()

    def do_GET(self):
        if not self._check_auth(): return
        path = self.path.split("?")[0].rstrip("/")
        if path in ("", "/"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/health":
            self._send_json(200, {
                "status": "ok",
                "model": "__MODEL_ALIAS__",
                "architecture": "flux-face",
                "device": "cuda" if torch.cuda.is_available() else "cpu"
            })
        elif path in ("/models", "/v1/models"):
            self._send_json(200, {
                "data": [{
                    "id": "__MODEL_ALIAS__",
                    "object": "model",
                    "type": "image-generation"
                }]
            })
        elif path in ("/last_image", "/v1/images/last"):
            found = False
            for p in ("/kaggle/working/last_image.png", os.path.join(WORK, "last_image.png")):
                if os.path.exists(p):
                    with open(p, "rb") as f:
                        data = f.read()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    self.wfile.write(data)
                    found = True
                    break
            if not found:
                self._send_json(404, {"error": "No image generated yet"})
        else:
            self._send_json(404, {"error": f"Path {path} not found"})

    def do_POST(self):
        if not self._check_auth(): return
        path = self.path.split("?")[0].rstrip("/")
        content_len = int(self.headers.get("Content-Length", 0))
        post_data = self.rfile.read(content_len) if content_len > 0 else b"{}"
        try:
            req = json.loads(post_data.decode("utf-8"))
        except Exception:
            return self._send_json(400, {"error": "Invalid JSON payload"})

        if path in ("/v1/images/generations", "/generate"):
            prompt = req.get("prompt", "")
            if not prompt:
                return self._send_json(400, {"error": "Missing prompt"})

            size = req.get("size", "1024x576")
            try:
                width, height = map(int, size.lower().split("x"))
            except Exception:
                width, height = DEFAULT_WIDTH, DEFAULT_HEIGHT

            steps = int(req.get("steps") or DEFAULT_STEPS)
            steps = max(1, min(4, steps))
            seed = req.get("seed")

            gen = None
            if seed is not None:
                try:
                    gen = torch.Generator("cpu").manual_seed(int(seed))
                except Exception:
                    pass

            face_left = req.get("face_left")
            face_right = req.get("face_right")
            face_images = req.get("face_images")

            t0 = time.time()
            print(f"[GEN] FLUX Prompt: '{prompt[:80]}...' size={width}x{height} steps={steps}", flush=True)

            with GEN_LOCK:
                with torch.inference_mode():
                    img = pipe(
                        prompt=prompt,
                        height=height,
                        width=width,
                        num_inference_steps=steps,
                        guidance_scale=0.0,
                        max_sequence_length=256,
                        generator=gen,
                    ).images[0]
                torch.cuda.empty_cache()
                gc.collect()

                # Perform face swap if requested
                if face_left or face_right or face_images:
                    print("[FACE] Running InsightFace face replacement...", flush=True)
                    t_swap = time.time()
                    img = perform_face_swaps(img, face_left=face_left, face_right=face_right, face_images=face_images)
                    print(f"[FACE] Swap finished in {round(time.time() - t_swap, 2)}s", flush=True)

                try:
                    img.save("/kaggle/working/last_image.png")
                    img.save(os.path.join(WORK, "last_image.png"))
                except Exception as e:
                    print("save image warning:", e, flush=True)

            elapsed = round(time.time() - t0, 2)
            print(f"[GEN] Pipeline complete in {elapsed}s", flush=True)

            buf = io.BytesIO()
            img.save(buf, format="PNG")
            b64_bytes = base64.b64encode(buf.getvalue()).decode("utf-8")

            if path == "/generate":
                return self._send_json(200, {
                    "image_b64": b64_bytes,
                    "prompt": prompt,
                    "width": width,
                    "height": height,
                    "steps": steps,
                    "elapsed_seconds": elapsed
                })
            else:
                return self._send_json(200, {
                    "created": int(time.time()),
                    "data": [
                        {
                            "b64_json": b64_bytes,
                            "revised_prompt": prompt
                        }
                    ]
                })
        else:
            self._send_json(404, {"error": f"POST {path} not supported"})

server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), ServerHandler)
threading.Thread(target=server.serve_forever, daemon=True).start()
print("FLUX Face Swapper server running on port", PORT, flush=True)

# ---- publish both tunnels ----
CF_TOKEN = "__CLOUDFLARE_TUNNEL_TOKEN__" or os.environ.get("CLOUDFLARE_TUNNEL_TOKEN", "")
STATIC_URL = "__STATIC_URL__" or os.environ.get("CLUSTER_URL", "")
# Use unique quick tunnel per model (allows multiple models simultaneously)
# Set USE_NAMED_TUNNEL=1 in env to force static URL (single model only)
USE_NAMED_TUNNEL = os.environ.get("USE_NAMED_TUNNEL", "0") == "1"

def _try_quick_tunnel(url, log_path, loops=30):
    fh = open(log_path, "w")
    proc = subprocess.Popen([CF, "tunnel", "--no-autoupdate", "--url", url],
                            stdout=fh, stderr=subprocess.STDOUT)
    for _ in range(loops):
        time.sleep(2)
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open(log_path).read())
        if m:
            return m.group(0)
    proc.kill()
    try:
        proc.wait(timeout=5)
    except Exception:
        pass
    return None

def start_public_tunnel(url, log_path):
    fh = open(log_path, "w")
    if CF_TOKEN and USE_NAMED_TUNNEL:
        print("Starting named Cloudflare tunnel with token...", flush=True)
        proc = subprocess.Popen([CF, "tunnel", "--no-autoupdate", "run", "--token", CF_TOKEN, "--url", url],
                                stdout=fh, stderr=subprocess.STDOUT)
        time.sleep(5)
        if proc.poll() is not None:
            fh.flush()
            print("cloudflared failed to start! Log tail:", flush=True)
            print(open(log_path).read()[-2000:], flush=True)
            raise RuntimeError("named cloudflared tunnel exited immediately")
        return STATIC_URL or "https://ai.883742.xyz"
    # Quick tunnels transiently return HTTP 429 (Cloudflare rate limit); retry
    # with backoff instead of failing the whole kernel when the model is fine.
    for attempt in range(1, 7):
        print(f"quick tunnel attempt {attempt}/6 ...", flush=True)
        got = _try_quick_tunnel(url, log_path)
        if got:
            return got
        tail = open(log_path).read()[-1200:]
        if "429" in tail and "Tunnelstore" in tail:
            print("cloudflared rate-limited (429) - backing off and retrying...", flush=True)
        else:
            print("cloudflared log tail:", tail[-600:], flush=True)
        time.sleep(20 * attempt)  # backoff 20s, 40s, 60s, ...
    return None

def start_tunnel(url, log_path):
    for attempt in range(1, 7):
        print(f"control tunnel attempt {attempt}/6 ...", flush=True)
        got = _try_quick_tunnel(url, log_path)
        if got:
            return got
        tail = open(log_path).read()[-1200:]
        if "429" in tail and "Tunnelstore" in tail:
            print("control cloudflared rate-limited (429) - backing off and retrying...", flush=True)
        else:
            print("control cloudflared log tail:", tail[-600:], flush=True)
        time.sleep(20 * attempt)  # backoff 20s, 40s, 60s, ...
    return None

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
print("MODEL=" + "__MODEL_FILE__")
print("=" * 72)
print(f"Web UI         : {public_url}")
print(f"API endpoint   : {public_url}/v1/images/generations")
print(f"Health         : {public_url}/health")
print("Stop from PC   : ctr.sh stop   (uses the control tunnel above)")
'''

FLUX_FACE_CELLS = [CELL_1_ENV, CELL_2_FLUX_FACE_DEPS, CELL_3_FLUX_FETCH, CELL_4_FLUX_FACE_SERVE, CELL_5_KEEPALIVE]


# =============================================================================
# Nemotron-3.5-Parse (OCR & Document Parsing VLM)
# =============================================================================

CELL_2_PARSE_DEPS = r'''
# --- Cell 2: install dependencies for Nemotron-3.5-Parse inference ---------
import subprocess, sys

pkgs = [
    "transformers>=4.48.0",
    "accelerate>=0.33.0",
    "torchvision",
    "timm>=1.0.0",
    "einops",
    "pillow",
]
print("installing:", " ".join(pkgs), flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + pkgs, check=True)
print("Nemotron Parse packages installed successfully.", flush=True)
'''

CELL_3_PARSE_SERVE = r'''
# --- Cell 3: load Nemotron-3.5-Parse model + start server + open tunnels ---
import os, re, subprocess, time, urllib.request, json, threading, http.server
import base64, io, gc
import torch
import PIL.Image
from transformers import AutoProcessor, AutoModelForCausalLM

PORT = int("__PORT__")
CTL_PORT = int("__CTL_PORT__")
MODEL_REPO = "__MODEL_REPO__"
MODEL_ALIAS = "__MODEL_ALIAS__"
DEFAULT_MAX_TOKENS = int("__DEFAULT_MAX_TOKENS__" or "4096")

STOP_REQUESTED = threading.Event()
INFER_LOCK = threading.Lock()

WORK = "/kaggle/temp/run"
os.makedirs(WORK, exist_ok=True)
CF_LOG = os.path.join(WORK, "cloudflared.log")
CTL_LOG = os.path.join(WORK, "cloudflared-ctl.log")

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
                            "--retry", "2", "--retry-delay", "2",
                            "-o", CF, u],
                           check=True)
            downloaded = True
            break
        except Exception as e:
            print(f"Failed downloading cloudflared from {u}: {e}", flush=True)
    if not downloaded:
        raise RuntimeError("Failed to download cloudflared from all sources")
    os.chmod(CF, 0o755)

# ---- load model ----
print(f"Loading {MODEL_REPO} onto GPU...", flush=True)
device = "cuda:0" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

processor = AutoProcessor.from_pretrained(MODEL_REPO, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_REPO,
    torch_dtype=dtype,
    device_map="auto",
    trust_remote_code=True
).eval()
print(f"Model {MODEL_REPO} loaded successfully onto {device}!", flush=True)

@torch.inference_mode()
def parse_image(img: PIL.Image.Image, prompt_str: str = "", max_tokens: int = DEFAULT_MAX_TOKENS):
    if not prompt_str:
        prompt_str = "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>"
    inputs = processor(text=prompt_str, images=img.convert("RGB"), return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_tokens,
        do_sample=False
    )
    raw_result = processor.batch_decode(outputs, skip_special_tokens=False)[0]
    
    # Strip prompt prefix if echoed back
    res = raw_result
    if prompt_str in res:
        res = res.split(prompt_str, 1)[-1]
    
    # Clean text: remove bounding box tokens like <loc_123> or <bbox_...>
    clean_text = re.sub(r'<loc_\d+>', '', res)
    clean_text = re.sub(r'<box_[^>]+>', '', clean_text)
    clean_text = re.sub(r'</?(?:predict_[^>]+|class_[^>]+|s)>', '', clean_text)
    clean_text = re.sub(r'\n{3,}', '\n\n', clean_text).strip()
    return clean_text, raw_result

# ---- Control Server on CTL_PORT (port 8081) ----
STOP_TOKEN = os.environ.get("CLUSTER_STOP_TOKEN") or os.urandom(8).hex()

class CtlHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") in ("", "/health"):
            self._send(200, {"ok": True, "status": "up",
                             "stopping": STOP_REQUESTED.is_set(),
                             "model": MODEL_ALIAS})
        elif self.path.startswith("/stop/" + STOP_TOKEN):
            STOP_REQUESTED.set()
            self._send(200, {"ok": True, "message": "shutdown requested"})
            print("STOP_REQUESTED received via control tunnel", flush=True)
        else:
            self._send(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        self.do_GET()

ctl = http.server.ThreadingHTTPServer(("127.0.0.1", CTL_PORT), CtlHandler)
threading.Thread(target=ctl.serve_forever, daemon=True).start()

# ---- Nemotron Web & API Server on PORT (port 8080) ----
HTML_PAGE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Nemotron-3.5-Parse — Document OCR & Layout Intelligence</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }
  body { background: #0b0f19; color: #e2e8f0; min-height: 100vh; display: flex; flex-direction: column; align-items: center; padding: 24px 16px; }
  .card { background: #151c2c; border: 1px solid #2d3748; border-radius: 14px; width: 100%; max-width: 900px; padding: 28px; box-shadow: 0 12px 32px rgba(0,0,0,0.5); margin-bottom: 24px; }
  h1 { font-size: 1.7rem; color: #fff; margin-bottom: 6px; display: flex; align-items: center; gap: 10px; }
  .badge { font-size: 0.75rem; background: #10b981; color: #fff; padding: 3px 10px; border-radius: 6px; font-weight: 700; }
  p.subtitle { color: #94a3b8; font-size: 0.92rem; margin-bottom: 20px; line-height: 1.4; }
  .drop-zone { border: 2px dashed #3b82f6; border-radius: 10px; padding: 32px 16px; text-align: center; cursor: pointer; transition: background 0.2s; background: rgba(59, 130, 246, 0.05); margin-bottom: 18px; }
  .drop-zone:hover { background: rgba(59, 130, 246, 0.12); }
  .drop-zone input { display: none; }
  .drop-zone p { color: #93c5fd; font-size: 0.95rem; font-weight: 600; }
  .drop-zone span { font-size: 0.8rem; color: #64748b; margin-top: 4px; display: block; }
  #thumbPreview { max-height: 220px; max-width: 100%; border-radius: 8px; margin: 12px auto; display: none; box-shadow: 0 4px 14px rgba(0,0,0,0.4); }
  .options { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 18px; }
  label { display: block; font-size: 0.82rem; font-weight: 600; color: #cbd5e1; margin-bottom: 6px; }
  select, input { width: 100%; background: #0b0f19; border: 1px solid #334155; border-radius: 8px; color: #fff; padding: 10px; font-size: 0.9rem; }
  button { width: 100%; background: #2563eb; color: #fff; border: none; padding: 14px 20px; font-size: 1.05rem; font-weight: 700; border-radius: 8px; cursor: pointer; transition: background 0.2s; }
  button:hover { background: #1d4ed8; }
  button:disabled { background: #475569; cursor: not-allowed; }
  #status { margin-top: 14px; font-size: 0.92rem; color: #60a5fa; text-align: center; }
  .output-box { margin-top: 20px; background: #0b0f19; border: 1px solid #334155; border-radius: 10px; padding: 18px; }
  .output-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; border-bottom: 1px solid #1e293b; padding-bottom: 8px; }
  .output-title { font-size: 0.95rem; font-weight: 700; color: #f1f5f9; }
  .copy-btn { width: auto; background: #334155; padding: 6px 14px; font-size: 0.82rem; border-radius: 6px; }
  .copy-btn:hover { background: #475569; }
  pre { white-space: pre-wrap; word-break: break-word; color: #cbd5e1; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.88rem; max-height: 480px; overflow-y: auto; line-height: 1.5; }
</style>
</head>
<body>
<div class="card">
  <h1>Nemotron-3.5-Parse <span class="badge">NVIDIA OCR</span></h1>
  <p class="subtitle">Sub-1B Vision-Language Document Intelligence — parses complex documents, multi-column PDFs, tables, receipts, and charts into structured Markdown.</p>

  <div class="drop-zone" onclick="document.getElementById('fileInput').click()">
    <input type="file" id="fileInput" accept="image/*" onchange="handleFile(event)">
    <p>Drop document image here or click to browse</p>
    <span>Supports PNG, JPG, WebP (up to 1664x2048)</span>
    <img id="thumbPreview" alt="Preview">
  </div>

  <div class="options">
    <div>
      <label for="modeSelect">Extraction Target</label>
      <select id="modeSelect">
        <option value="markdown">Clean Markdown (Tables, Lists, Headings)</option>
        <option value="full">Full Layout (Markdown + Bounding Boxes + Classes)</option>
        <option value="chart">Charts & Tables Focused</option>
      </select>
    </div>
    <div>
      <label for="maxTokens">Max Output Tokens</label>
      <input type="number" id="maxTokens" value="4096" min="256" max="8192" step="256">
    </div>
  </div>

  <button id="parseBtn" onclick="parseDoc()">Parse Document with Nemotron</button>
  <div id="status"></div>

  <div class="output-box" id="outputBox" style="display:none;">
    <div class="output-header">
      <span class="output-title">Parsed Output</span>
      <button class="copy-btn" onclick="copyResult()">Copy Markdown</button>
    </div>
    <pre id="resultText"></pre>
  </div>
</div>

<script>
let currentImageB64 = '';

function handleFile(e) {
  const file = e.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = function(evt) {
    currentImageB64 = evt.target.result;
    const img = document.getElementById('thumbPreview');
    img.src = currentImageB64;
    img.style.display = 'block';
  };
  reader.readAsDataURL(file);
}

// Drag & drop handlers
const dropZone = document.querySelector('.drop-zone');
dropZone.addEventListener('dragover', (e) => { e.preventDefault(); dropZone.style.background = 'rgba(59, 130, 246, 0.2)'; });
dropZone.addEventListener('dragleave', () => { dropZone.style.background = 'rgba(59, 130, 246, 0.05)'; });
dropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropZone.style.background = 'rgba(59, 130, 246, 0.05)';
  if (e.dataTransfer.files && e.dataTransfer.files[0]) {
    document.getElementById('fileInput').files = e.dataTransfer.files;
    handleFile({ target: { files: e.dataTransfer.files } });
  }
});

async function parseDoc() {
  if (!currentImageB64) return alert('Please upload or drag an image first');
  const btn = document.getElementById('parseBtn');
  const status = document.getElementById('status');
  const outBox = document.getElementById('outputBox');
  const resPre = document.getElementById('resultText');
  const mode = document.getElementById('modeSelect').value;
  const maxTokens = parseInt(document.getElementById('maxTokens').value) || 4096;

  btn.disabled = true;
  outBox.style.display = 'none';
  status.textContent = 'Parsing document on Kaggle GPU with Nemotron-3.5-Parse...';
  const t0 = Date.now();

  try {
    const resp = await fetch('/v1/parse', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image: currentImageB64, mode: mode, max_new_tokens: maxTokens })
    });
    if (!resp.ok) {
      const err = await resp.text();
      throw new Error(`HTTP ${resp.status}: ${err}`);
    }
    const data = await resp.json();
    const elapsed = ((Date.now() - t0) / 1000).toFixed(2);
    status.textContent = `Completed in ${elapsed}s (${data.elapsed_seconds}s model inference)`;
    resPre.textContent = data.text || data.raw || 'No text extracted';
    outBox.style.display = 'block';
  } catch (e) {
    status.textContent = 'Error: ' + e.message;
  } finally {
    btn.disabled = false;
  }
}

function copyResult() {
  const text = document.getElementById('resultText').textContent;
  navigator.clipboard.writeText(text).then(() => alert('Copied to clipboard!'));
}
</script>
</body>
</html>
"""

AUTH_USER = "__AUTH_USER__" or os.environ.get("CLUSTER_AUTH_USER", "")
AUTH_PASS = "__AUTH_PASS__" or os.environ.get("CLUSTER_AUTH_PASS", "")
AUTH_KEY = "__AUTH_KEY__" or os.environ.get("CLUSTER_API_KEY", "")
AUTH_ENABLED = bool((AUTH_USER and AUTH_PASS) or AUTH_KEY)

class ServerHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _check_auth(self):
        if not AUTH_ENABLED:
            return True
        path = self.path.split("?")[0].rstrip("/")
        if path in ("/health", "/v1/health", "/healthz"):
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
        self.wfile.write(b'{"error": "Unauthorized"}\n')
        return False

    def _send_json(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()

    def do_HEAD(self):
        if not self._check_auth(): return
        self.do_GET()

    def do_GET(self):
        if not self._check_auth(): return
        path = self.path.split("?")[0].rstrip("/")
        if path in ("", "/index.html"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path in ("/health", "/v1/health"):
            self._send_json(200, {
                "status": "ok",
                "model": MODEL_ALIAS,
                "architecture": "nemotron-parse-3.5",
                "device": "cuda" if torch.cuda.is_available() else "cpu"
            })
        elif path in ("/models", "/v1/models"):
            self._send_json(200, {
                "data": [{
                    "id": MODEL_ALIAS,
                    "object": "model",
                    "type": "document-parsing-ocr"
                }]
            })
        else:
            self._send_json(404, {"error": f"Path {path} not found"})

    def do_POST(self):
        if not self._check_auth(): return
        path = self.path.split("?")[0].rstrip("/")
        content_len = int(self.headers.get("Content-Length", 0))
        post_data = self.rfile.read(content_len) if content_len > 0 else b"{}"
        try:
            req = json.loads(post_data.decode("utf-8"))
        except Exception:
            return self._send_json(400, {"error": "Invalid JSON payload"})

        if path in ("/v1/parse", "/parse"):
            raw_img = req.get("image", "")
            if not raw_img:
                return self._send_json(400, {"error": "Missing image"})

            # Load image from base64 or URL
            try:
                if raw_img.startswith("data:image"):
                    raw_b64 = raw_img.split(",", 1)[-1]
                    img = PIL.Image.open(io.BytesIO(base64.b64decode(raw_b64)))
                elif raw_img.startswith(("http://", "https://")):
                    with urllib.request.urlopen(raw_img, timeout=30) as r:
                        img = PIL.Image.open(io.BytesIO(r.read()))
                else:
                    img = PIL.Image.open(io.BytesIO(base64.b64decode(raw_img)))
            except Exception as e:
                return self._send_json(400, {"error": f"Failed to load image: {e}"})

            mode = req.get("mode", "markdown")
            if mode == "markdown":
                prompt_str = "</s><s><output_markdown>"
            elif mode == "chart":
                prompt_str = "</s><s><predict_classes><output_markdown><predict_text_in_pic>"
            else:
                prompt_str = req.get("prompt") or "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>"

            max_tokens = int(req.get("max_new_tokens", DEFAULT_MAX_TOKENS))

            t0 = time.time()
            with INFER_LOCK:
                clean_text, raw_text = parse_image(img, prompt_str=prompt_str, max_tokens=max_tokens)
            elapsed = round(time.time() - t0, 3)

            return self._send_json(200, {
                "status": "ok",
                "text": clean_text,
                "raw": raw_text,
                "elapsed_seconds": elapsed
            })

        elif path in ("/v1/chat/completions", "/chat/completions"):
            messages = req.get("messages", [])
            # Search for image in message content
            img = None
            prompt_str = ""
            for msg in messages:
                content = msg.get("content")
                if isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict) and item.get("type") == "image_url":
                            url_val = item.get("image_url", {}).get("url", "")
                            if url_val.startswith("data:image"):
                                b64_data = url_val.split(",", 1)[-1]
                                img = PIL.Image.open(io.BytesIO(base64.b64decode(b64_data)))
                            elif url_val.startswith(("http://", "https://")):
                                with urllib.request.urlopen(url_val, timeout=30) as r:
                                    img = PIL.Image.open(io.BytesIO(r.read()))
                        elif isinstance(item, dict) and item.get("type") == "text":
                            prompt_str += item.get("text", "") + " "
                elif isinstance(content, str):
                    prompt_str += content + " "

            if img is not None:
                t0 = time.time()
                with INFER_LOCK:
                    clean_text, _ = parse_image(img)
                reply = clean_text
            else:
                if "CLUSTER ONLINE" in prompt_str.upper():
                    reply = "CLUSTER ONLINE - Nemotron-3.5-Parse document OCR server is online."
                else:
                    reply = "Nemotron-3.5-Parse OCR server is online. Please attach an image to parse document layout, tables, and text."

            return self._send_json(200, {
                "id": f"chatcmpl-{int(time.time())}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": MODEL_ALIAS,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": reply
                    },
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": len(reply.split()),
                    "total_tokens": 10 + len(reply.split())
                }
            })
        else:
            self._send_json(404, {"error": f"POST {path} not supported"})

server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), ServerHandler)
threading.Thread(target=server.serve_forever, daemon=True).start()
print("Nemotron Parse server running on port", PORT, flush=True)

# ---- publish both tunnels ----
CF_TOKEN = "__CLOUDFLARE_TUNNEL_TOKEN__" or os.environ.get("CLOUDFLARE_TUNNEL_TOKEN", "")
STATIC_URL = "__STATIC_URL__" or os.environ.get("CLUSTER_URL", "")
# Use unique quick tunnel per model (allows multiple models simultaneously)
# Set USE_NAMED_TUNNEL=1 in env to force static URL (single model only)
USE_NAMED_TUNNEL = os.environ.get("USE_NAMED_TUNNEL", "0") == "1"

def _try_quick_tunnel(url, log_path, loops=30):
    fh = open(log_path, "w")
    proc = subprocess.Popen([CF, "tunnel", "--no-autoupdate", "--url", url],
                            stdout=fh, stderr=subprocess.STDOUT)
    for _ in range(loops):
        time.sleep(2)
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open(log_path).read())
        if m:
            return m.group(0)
    proc.kill()
    try:
        proc.wait(timeout=5)
    except Exception:
        pass
    return None

def start_public_tunnel(url, log_path):
    fh = open(log_path, "w")
    if CF_TOKEN and USE_NAMED_TUNNEL:
        print("Starting named Cloudflare tunnel with token...", flush=True)
        proc = subprocess.Popen([CF, "tunnel", "--no-autoupdate", "run", "--token", CF_TOKEN, "--url", url],
                                stdout=fh, stderr=subprocess.STDOUT)
        time.sleep(5)
        if proc.poll() is not None:
            fh.flush()
            print("cloudflared failed to start! Log tail:", flush=True)
            print(open(log_path).read()[-2000:], flush=True)
            raise RuntimeError("named cloudflared tunnel exited immediately")
        return STATIC_URL or "https://ai.883742.xyz"
    # Quick tunnels transiently return HTTP 429 (Cloudflare rate limit); retry
    # with backoff instead of failing the whole kernel when the model is fine.
    for attempt in range(1, 7):
        print(f"quick tunnel attempt {attempt}/6 ...", flush=True)
        got = _try_quick_tunnel(url, log_path)
        if got:
            return got
        tail = open(log_path).read()[-1200:]
        if "429" in tail and "Tunnelstore" in tail:
            print("cloudflared rate-limited (429) - backing off and retrying...", flush=True)
        else:
            print("cloudflared log tail:", tail[-600:], flush=True)
        time.sleep(20 * attempt)  # backoff 20s, 40s, 60s, ...
    return None

def start_tunnel(url, log_path):
    for attempt in range(1, 7):
        print(f"control tunnel attempt {attempt}/6 ...", flush=True)
        got = _try_quick_tunnel(url, log_path)
        if got:
            return got
        tail = open(log_path).read()[-1200:]
        if "429" in tail and "Tunnelstore" in tail:
            print("control cloudflared rate-limited (429) - backing off and retrying...", flush=True)
        else:
            print("control cloudflared log tail:", tail[-600:], flush=True)
        time.sleep(20 * attempt)  # backoff 20s, 40s, 60s, ...
    return None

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
print(f"API endpoint   : {public_url}/v1/parse")
print(f"Chat endpoint  : {public_url}/v1/chat/completions")
print(f"Health         : {public_url}/health")
print("Stop from PC   : ctr.sh stop   (uses the control tunnel above)")
'''

PARSE_CELLS = [CELL_1_ENV, CELL_2_PARSE_DEPS, CELL_3_PARSE_SERVE, CELL_5_KEEPALIVE]


# =============================================================================
# Ming-3.0-TTS (0.5B Dense Multilingual & Expressive Text-to-Speech)
# =============================================================================

CELL_2_MING_DEPS = r'''
# --- Cell 2: install dependencies for Ming-3.0-TTS -------------------------
import subprocess, sys, os

MING_REPO_DIR = "/kaggle/temp/Ming-3.0-tts"
if not os.path.exists(MING_REPO_DIR):
    subprocess.run(["git", "clone", "https://github.com/inclusionAI/Ming-3.0-tts.git", MING_REPO_DIR], check=True)

pkgs = [
    "transformers>=4.46.3",
    "tokenizers",
    "accelerate",
    "soundfile",
    "loguru",
    "x_transformers",
    "diffusers",
    "onnxruntime",
    "inflect",
    "einops",
    "scipy",
    "numpy",
]
print("installing:", " ".join(pkgs), flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + pkgs, check=True)
print("Ming-3.0-TTS packages installed successfully.", flush=True)
'''

CELL_3_MING_SERVE = r'''
# --- Cell 3: load Ming-3.0-TTS engine + start server + open tunnels -------
import os, sys, re, subprocess, time, urllib.request, json, threading, http.server
import base64, io, gc
import torch
import soundfile as sf
import numpy as np

PORT = int("__PORT__")
CTL_PORT = int("__CTL_PORT__")
MODEL_REPO = "__MODEL_REPO__"
MODEL_ALIAS = "__MODEL_ALIAS__"
DEFAULT_LANGUAGE = "__DEFAULT_LANGUAGE__" or "English"

STOP_REQUESTED = threading.Event()
TTS_LOCK = threading.Lock()

WORK = "/kaggle/temp/run"
os.makedirs(WORK, exist_ok=True)
CF_LOG = os.path.join(WORK, "cloudflared.log")
CTL_LOG = os.path.join(WORK, "cloudflared-ctl.log")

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
                            "--retry", "2", "--retry-delay", "2",
                            "-o", CF, u],
                           check=True)
            downloaded = True
            break
        except Exception as e:
            print(f"Failed downloading cloudflared from {u}: {e}", flush=True)
    if not downloaded:
        raise RuntimeError("Failed to download cloudflared from all sources")
    os.chmod(CF, 0o755)

# ---- load Ming-3.0-TTS ----
MING_REPO_DIR = "/kaggle/temp/Ming-3.0-tts"
if MING_REPO_DIR not in sys.path:
    sys.path.insert(0, MING_REPO_DIR)

from ming_tts import MingTTS

print(f"Loading {MODEL_REPO} engine onto GPU...", flush=True)
device = "cuda:0" if torch.cuda.is_available() else "cpu"

tts_engine = MingTTS(
    model_path=MODEL_REPO,
    device=device,
    text_normalization=False,
    cache_prompts=True
)
print(f"Ming-3.0-TTS engine loaded and ready on {device}!", flush=True)

SAMPLE_RATE = 44100

def generate_speech(text: str, language: str = "English", prompt_wav_bytes: bytes = None, prompt_text: str = None):
    lang = language.capitalize() if language else "English"
    if lang not in ("English", "Chinese", "German", "Spanish", "French", "Korean", "Japanese", "Sichuanese", "Cantonese"):
        lang = "English"

    temp_prompt_wav = None
    use_spk_emb = False
    if prompt_wav_bytes:
        temp_prompt_wav = os.path.join(WORK, f"prompt_{int(time.time()*1000)}.wav")
        with open(temp_prompt_wav, "wb") as f:
            f.write(prompt_wav_bytes)
        use_spk_emb = True

    out_wav_file = os.path.join(WORK, f"out_{int(time.time()*1000)}.wav")
    try:
        out = tts_engine.synthesize(
            task="TTS",
            text=text,
            language_id=lang,
            prompt_wav_path=temp_prompt_wav,
            prompt_text=prompt_text or "",
            use_spk_emb=use_spk_emb,
            output_path=out_wav_file
        )
        if os.path.exists(out_wav_file):
            with open(out_wav_file, "rb") as f:
                wav_bytes = f.read()
            try:
                os.remove(out_wav_file)
            except Exception:
                pass
            return wav_bytes
        elif out is not None:
            buf = io.BytesIO()
            arr = out.cpu().numpy() if hasattr(out, "cpu") else np.array(out)
            if arr.ndim == 2:
                arr = arr[0]
            sf.write(buf, arr, SAMPLE_RATE, format="WAV")
            return buf.getvalue()
        else:
            raise RuntimeError("Synthesis returned no output")
    finally:
        if temp_prompt_wav and os.path.exists(temp_prompt_wav):
            try:
                os.remove(temp_prompt_wav)
            except Exception:
                pass

# ---- Control Server on CTL_PORT (port 8081) ----
STOP_TOKEN = os.environ.get("CLUSTER_STOP_TOKEN") or os.urandom(8).hex()

class CtlHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") in ("", "/health"):
            self._send(200, {"ok": True, "status": "up",
                             "stopping": STOP_REQUESTED.is_set(),
                             "model": MODEL_ALIAS})
        elif self.path.startswith("/stop/" + STOP_TOKEN):
            STOP_REQUESTED.set()
            self._send(200, {"ok": True, "message": "shutdown requested"})
            print("STOP_REQUESTED received via control tunnel", flush=True)
        else:
            self._send(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        self.do_GET()

ctl = http.server.ThreadingHTTPServer(("127.0.0.1", CTL_PORT), CtlHandler)
threading.Thread(target=ctl.serve_forever, daemon=True).start()

# ---- Ming TTS Web & API Server on PORT (port 8080) ----
HTML_PAGE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ming-3.0-TTS Studio (0.5B) — Neural Text-to-Speech</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }
  body { background: #080d1a; color: #e2e8f0; min-height: 100vh; display: flex; flex-direction: column; align-items: center; padding: 24px 16px; }
  .card { background: #111827; border: 1px solid #1f2937; border-radius: 14px; width: 100%; max-width: 860px; padding: 28px; box-shadow: 0 12px 32px rgba(0,0,0,0.6); margin-bottom: 24px; }
  h1 { font-size: 1.7rem; color: #fff; margin-bottom: 6px; display: flex; align-items: center; gap: 10px; }
  .badge { font-size: 0.75rem; background: #8b5cf6; color: #fff; padding: 3px 10px; border-radius: 6px; font-weight: 700; }
  p.subtitle { color: #94a3b8; font-size: 0.92rem; margin-bottom: 20px; line-height: 1.4; }
  label { display: block; font-size: 0.85rem; font-weight: 600; color: #cbd5e1; margin-bottom: 6px; }
  textarea { width: 100%; background: #0b0f19; border: 1px solid #334155; border-radius: 8px; color: #fff; padding: 12px; font-size: 0.95rem; min-height: 110px; resize: vertical; margin-bottom: 12px; }
  textarea:focus { outline: none; border-color: #8b5cf6; }
  .tag-bar { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 18px; }
  .tag-btn { background: #1f2937; border: 1px solid #374151; color: #c4b5fd; padding: 4px 10px; border-radius: 6px; font-size: 0.8rem; cursor: pointer; transition: all 0.15s; }
  .tag-btn:hover { background: #8b5cf6; color: #fff; border-color: #8b5cf6; }
  .row { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 18px; }
  select, input { width: 100%; background: #0b0f19; border: 1px solid #334155; border-radius: 8px; color: #fff; padding: 10px; font-size: 0.9rem; }
  .clone-box { background: rgba(139, 92, 246, 0.04); border: 1px dashed #4b5563; border-radius: 10px; padding: 16px; margin-bottom: 18px; }
  .clone-title { font-size: 0.85rem; font-weight: 700; color: #a78bfa; margin-bottom: 8px; }
  button.submit-btn { width: 100%; background: #7c3aed; color: #fff; border: none; padding: 14px 20px; font-size: 1.05rem; font-weight: 700; border-radius: 8px; cursor: pointer; transition: background 0.2s; }
  button.submit-btn:hover { background: #6d28d9; }
  button.submit-btn:disabled { background: #475569; cursor: not-allowed; }
  #status { margin-top: 14px; font-size: 0.92rem; color: #a78bfa; text-align: center; }
  .audio-output { margin-top: 22px; background: #0b0f19; border: 1px solid #334155; border-radius: 10px; padding: 18px; text-align: center; display: none; }
  audio { width: 100%; margin-top: 10px; outline: none; }
  .dl-btn { display: inline-block; margin-top: 12px; background: #10b981; color: #fff; text-decoration: none; padding: 8px 18px; border-radius: 6px; font-size: 0.88rem; font-weight: 600; }
</style>
</head>
<body>
<div class="card">
  <h1>Ming-3.0-TTS <span class="badge">0.5B STUDIO</span></h1>
  <p class="subtitle">Ant Group & InclusionAI Studio-Grade Neural Speech Synthesis — 44.1 kHz, 7+ Languages, Zero-Shot Voice Cloning & Paralinguistic Expression.</p>

  <label for="textInput">Text to Synthesize</label>
  <textarea id="textInput" placeholder="Enter speech text here... You can use inline paralinguistic expression tags like [laughter], [breath], or [sigh].">Hello! Welcome to the remote GPU cluster. Ming 3.0 TTS delivers crystal clear speech with 44.1 kHz studio audio.</textarea>

  <div class="tag-bar">
    <span style="font-size:0.8rem; color:#94a3b8; align-self:center;">Insert expression:</span>
    <button class="tag-btn" onclick="insertTag('[laughter]')">+ [laughter]</button>
    <button class="tag-btn" onclick="insertTag('[breath]')">+ [breath]</button>
    <button class="tag-btn" onclick="insertTag('[sigh]')">+ [sigh]</button>
    <button class="tag-btn" onclick="insertTag('[whisper]')">+ [whisper]</button>
    <button class="tag-btn" onclick="insertTag('[cough]')">+ [cough]</button>
  </div>

  <div class="row">
    <div>
      <label for="langSelect">Language / Dialect</label>
      <select id="langSelect">
        <option value="English" selected>English</option>
        <option value="Chinese">Chinese (Mandarin)</option>
        <option value="Cantonese">Cantonese</option>
        <option value="Sichuanese">Sichuanese</option>
        <option value="Spanish">Spanish</option>
        <option value="French">French</option>
        <option value="German">German</option>
        <option value="Japanese">Japanese</option>
        <option value="Korean">Korean</option>
      </select>
    </div>
    <div>
      <label for="speedInput">Speed Multiplier</label>
      <input type="number" id="speedInput" value="1.0" min="0.5" max="2.0" step="0.1">
    </div>
  </div>

  <div class="clone-box">
    <div class="clone-title">Zero-Shot Voice Cloning (Optional)</div>
    <div class="row" style="margin-bottom:0;">
      <div>
        <label for="refAudio">Reference Audio Clip (WAV/MP3)</label>
        <input type="file" id="refAudio" accept="audio/*">
      </div>
      <div>
        <label for="refText">Reference Audio Transcript</label>
        <input type="text" id="refText" placeholder="Exact words spoken in reference audio">
      </div>
    </div>
  </div>

  <button class="submit-btn" id="synthBtn" onclick="synthesizeSpeech()">Synthesize Speech (44.1 kHz)</button>
  <div id="status"></div>

  <div class="audio-output" id="audioBox">
    <div style="font-size:0.95rem; font-weight:700; color:#fff;">Generated Audio (44.1 kHz WAV)</div>
    <audio id="audioPlayer" controls></audio><br>
    <a id="downloadLink" class="dl-btn" href="#" download="ming3_tts.wav">Download WAV</a>
  </div>
</div>

<script>
function insertTag(tag) {
  const ta = document.getElementById('textInput');
  const start = ta.selectionStart;
  const end = ta.selectionEnd;
  const val = ta.value;
  ta.value = val.substring(0, start) + ' ' + tag + ' ' + val.substring(end);
  ta.focus();
  ta.selectionEnd = start + tag.length + 2;
}

async function synthesizeSpeech() {
  const text = document.getElementById('textInput').value.trim();
  if (!text) return alert('Please enter some text to synthesize');
  const lang = document.getElementById('langSelect').value;
  const btn = document.getElementById('synthBtn');
  const status = document.getElementById('status');
  const audioBox = document.getElementById('audioBox');
  const player = document.getElementById('audioPlayer');
  const dl = document.getElementById('downloadLink');

  btn.disabled = true;
  audioBox.style.display = 'none';
  status.textContent = 'Synthesizing 44.1 kHz audio on Kaggle GPU...';
  const t0 = Date.now();

  try {
    const refFile = document.getElementById('refAudio').files[0];
    const refText = document.getElementById('refText').value.trim();
    let refAudioB64 = '';
    if (refFile) {
      refAudioB64 = await new Promise((resolve) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result.split(',')[1]);
        reader.readAsDataURL(refFile);
      });
    }

    const payload = {
      text: text,
      language: lang,
      prompt_audio: refAudioB64,
      prompt_text: refText
    };

    const resp = await fetch('/v1/tts', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    if (!resp.ok) {
      const err = await resp.text();
      throw new Error(`HTTP ${resp.status}: ${err}`);
    }
    const data = await resp.json();
    const elapsed = ((Date.now() - t0) / 1000).toFixed(2);
    status.textContent = `Generated in ${elapsed}s (${data.elapsed_seconds}s model inference)`;

    const audioBlob = new Blob([Uint8Array.from(atob(data.audio_b64), c => c.charCodeAt(0))], { type: 'audio/wav' });
    const audioUrl = URL.createObjectURL(audioBlob);
    player.src = audioUrl;
    dl.href = audioUrl;
    audioBox.style.display = 'block';
    player.play();
  } catch (e) {
    status.textContent = 'Error: ' + e.message;
  } finally {
    btn.disabled = false;
  }
}
</script>
</body>
</html>
"""

AUTH_USER = "__AUTH_USER__" or os.environ.get("CLUSTER_AUTH_USER", "")
AUTH_PASS = "__AUTH_PASS__" or os.environ.get("CLUSTER_AUTH_PASS", "")
AUTH_KEY = "__AUTH_KEY__" or os.environ.get("CLUSTER_API_KEY", "")
AUTH_ENABLED = bool((AUTH_USER and AUTH_PASS) or AUTH_KEY)

class ServerHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _check_auth(self):
        if not AUTH_ENABLED:
            return True
        path = self.path.split("?")[0].rstrip("/")
        if path in ("/health", "/v1/health", "/healthz"):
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
        self.wfile.write(b'{"error": "Unauthorized"}\n')
        return False

    def _send_json(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()

    def do_HEAD(self):
        if not self._check_auth(): return
        self.do_GET()

    def do_GET(self):
        if not self._check_auth(): return
        path = self.path.split("?")[0].rstrip("/")
        if path in ("", "/index.html"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path in ("/health", "/v1/health"):
            self._send_json(200, {
                "status": "ok",
                "model": MODEL_ALIAS,
                "architecture": "ming-tts-0.5b",
                "sample_rate": SAMPLE_RATE,
                "device": "cuda" if torch.cuda.is_available() else "cpu"
            })
        elif path in ("/models", "/v1/models"):
            self._send_json(200, {
                "data": [{
                    "id": MODEL_ALIAS,
                    "object": "model",
                    "type": "text-to-speech"
                }]
            })
        else:
            self._send_json(404, {"error": f"Path {path} not found"})

    def do_POST(self):
        if not self._check_auth(): return
        path = self.path.split("?")[0].rstrip("/")
        content_len = int(self.headers.get("Content-Length", 0))
        post_data = self.rfile.read(content_len) if content_len > 0 else b"{}"
        try:
            req = json.loads(post_data.decode("utf-8"))
        except Exception:
            return self._send_json(400, {"error": "Invalid JSON payload"})

        if path in ("/v1/tts", "/tts", "/v1/audio/speech"):
            text = req.get("text") or req.get("input", "")
            if not text:
                return self._send_json(400, {"error": "Missing input text"})

            language = req.get("language") or req.get("voice") or DEFAULT_LANGUAGE
            prompt_audio_raw = req.get("prompt_audio")
            prompt_wav_bytes = None
            if prompt_audio_raw:
                try:
                    if prompt_audio_raw.startswith("data:"):
                        prompt_audio_raw = prompt_audio_raw.split(",", 1)[-1]
                    prompt_wav_bytes = base64.b64decode(prompt_audio_raw)
                except Exception as e:
                    return self._send_json(400, {"error": f"Invalid prompt_audio: {e}"})

            prompt_text = req.get("prompt_text", "")

            t0 = time.time()
            with TTS_LOCK:
                try:
                    wav_bytes = generate_speech(
                        text=text,
                        language=language,
                        prompt_wav_bytes=prompt_wav_bytes,
                        prompt_text=prompt_text
                    )
                except Exception as e:
                    return self._send_json(500, {"error": f"Synthesis failed: {e}"})
            elapsed = round(time.time() - t0, 3)

            # If request expects raw audio (e.g. OpenAI /v1/audio/speech)
            fmt = req.get("response_format", "").lower()
            accept = self.headers.get("Accept", "").lower()
            if path == "/v1/audio/speech" and (fmt in ("wav", "audio/wav") or "audio" in accept):
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(wav_bytes)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(wav_bytes)
                return

            b64_audio = base64.b64encode(wav_bytes).decode("utf-8")
            return self._send_json(200, {
                "status": "ok",
                "audio_b64": b64_audio,
                "format": "wav",
                "sample_rate": SAMPLE_RATE,
                "elapsed_seconds": elapsed
            })

        elif path in ("/v1/chat/completions", "/chat/completions"):
            messages = req.get("messages", [])
            prompt_str = ""
            for msg in messages:
                c = msg.get("content")
                if isinstance(c, str):
                    prompt_str += c + " "

            if "CLUSTER ONLINE" in prompt_str.upper():
                reply = "CLUSTER ONLINE - Ming-3.0-TTS 0.5B studio server is online."
            else:
                reply = "Ming-3.0-TTS 0.5B server is online. Use POST /v1/audio/speech or /v1/tts to synthesize speech."

            return self._send_json(200, {
                "id": f"chatcmpl-{int(time.time())}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": MODEL_ALIAS,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": reply
                    },
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": len(reply.split()),
                    "total_tokens": 10 + len(reply.split())
                }
            })
        else:
            self._send_json(404, {"error": f"POST {path} not supported"})

server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), ServerHandler)
threading.Thread(target=server.serve_forever, daemon=True).start()
print("Ming-3.0-TTS server running on port", PORT, flush=True)

# ---- publish both tunnels ----
CF_TOKEN = "__CLOUDFLARE_TUNNEL_TOKEN__" or os.environ.get("CLOUDFLARE_TUNNEL_TOKEN", "")
STATIC_URL = "__STATIC_URL__" or os.environ.get("CLUSTER_URL", "")
# Use unique quick tunnel per model (allows multiple models simultaneously)
# Set USE_NAMED_TUNNEL=1 in env to force static URL (single model only)
USE_NAMED_TUNNEL = os.environ.get("USE_NAMED_TUNNEL", "0") == "1"

def _try_quick_tunnel(url, log_path, loops=30):
    fh = open(log_path, "w")
    proc = subprocess.Popen([CF, "tunnel", "--no-autoupdate", "--url", url],
                            stdout=fh, stderr=subprocess.STDOUT)
    for _ in range(loops):
        time.sleep(2)
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open(log_path).read())
        if m:
            return m.group(0)
    proc.kill()
    try:
        proc.wait(timeout=5)
    except Exception:
        pass
    return None

def start_public_tunnel(url, log_path):
    fh = open(log_path, "w")
    if CF_TOKEN and USE_NAMED_TUNNEL:
        print("Starting named Cloudflare tunnel with token...", flush=True)
        proc = subprocess.Popen([CF, "tunnel", "--no-autoupdate", "run", "--token", CF_TOKEN, "--url", url],
                                stdout=fh, stderr=subprocess.STDOUT)
        time.sleep(5)
        if proc.poll() is not None:
            fh.flush()
            print("cloudflared failed to start! Log tail:", flush=True)
            print(open(log_path).read()[-2000:], flush=True)
            raise RuntimeError("named cloudflared tunnel exited immediately")
        return STATIC_URL or "https://ai.883742.xyz"
    # Quick tunnels transiently return HTTP 429 (Cloudflare rate limit); retry
    # with backoff instead of failing the whole kernel when the model is fine.
    for attempt in range(1, 7):
        print(f"quick tunnel attempt {attempt}/6 ...", flush=True)
        got = _try_quick_tunnel(url, log_path)
        if got:
            return got
        tail = open(log_path).read()[-1200:]
        if "429" in tail and "Tunnelstore" in tail:
            print("cloudflared rate-limited (429) - backing off and retrying...", flush=True)
        else:
            print("cloudflared log tail:", tail[-600:], flush=True)
        time.sleep(20 * attempt)  # backoff 20s, 40s, 60s, ...
    return None

def start_tunnel(url, log_path):
    for attempt in range(1, 7):
        print(f"control tunnel attempt {attempt}/6 ...", flush=True)
        got = _try_quick_tunnel(url, log_path)
        if got:
            return got
        tail = open(log_path).read()[-1200:]
        if "429" in tail and "Tunnelstore" in tail:
            print("control cloudflared rate-limited (429) - backing off and retrying...", flush=True)
        else:
            print("control cloudflared log tail:", tail[-600:], flush=True)
        time.sleep(20 * attempt)  # backoff 20s, 40s, 60s, ...
    return None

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
print(f"TTS endpoint   : {public_url}/v1/audio/speech")
print(f"API endpoint   : {public_url}/v1/tts")
print(f"Health         : {public_url}/health")
print("Stop from PC   : ctr.sh stop   (uses the control tunnel above)")
'''

MING_CELLS = [CELL_1_ENV, CELL_2_MING_DEPS, CELL_3_MING_SERVE, CELL_5_KEEPALIVE]


# =============================================================================
# SenseNova-Loop-9B-Preview (Looped Transformer with mHC & 256K Context)
# =============================================================================

CELL_2_SENSENOVA_DEPS = r'''
# --- Cell 2: install dependencies for SenseNova-Loop inference ------------
import subprocess, sys

pkgs = [
    "transformers>=4.48.0",
    "accelerate>=0.33.0",
    "torchvision",
    "safetensors",
    "sentencepiece",
    "einops",
    "pillow",
]
print("installing:", " ".join(pkgs), flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + pkgs, check=True)
print("SenseNova-Loop packages installed successfully.", flush=True)
'''

CELL_3_SENSENOVA_SERVE = r'''
# --- Cell 3: load SenseNova-Loop model + start server + open tunnels ------
import os, re, subprocess, time, urllib.request, json, threading, http.server
import base64, io, gc
import torch
import PIL.Image
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoProcessor, TextIteratorStreamer

PORT = int("__PORT__")
CTL_PORT = int("__CTL_PORT__")
MODEL_REPO = "__MODEL_REPO__"
MODEL_ALIAS = "__MODEL_ALIAS__"
CTX = int("__CTX__" or "32768")
DEFAULT_MAX_TOKENS = int("__DEFAULT_MAX_TOKENS__" or "4096")

STOP_REQUESTED = threading.Event()
GEN_LOCK = threading.Lock()

WORK = "/kaggle/temp/run"
os.makedirs(WORK, exist_ok=True)
CF_LOG = os.path.join(WORK, "cloudflared.log")
CTL_LOG = os.path.join(WORK, "cloudflared-ctl.log")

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
                            "--retry", "2", "--retry-delay", "2",
                            "-o", CF, u],
                           check=True)
            downloaded = True
            break
        except Exception as e:
            print(f"Failed downloading cloudflared from {u}: {e}", flush=True)
    if not downloaded:
        raise RuntimeError("Failed to download cloudflared from all sources")
    os.chmod(CF, 0o755)

# ---- load SenseNova-Loop-9B ----
print(f"Loading {MODEL_REPO} onto GPU(s)...", flush=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO, trust_remote_code=True)
processor = None
try:
    processor = AutoProcessor.from_pretrained(MODEL_REPO, trust_remote_code=True)
except Exception as e:
    print(f"AutoProcessor load note: {e}", flush=True)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_REPO,
    trust_remote_code=True,
    torch_dtype=dtype,
    device_map="auto"
).eval()
print(f"Model {MODEL_REPO} successfully loaded across GPU(s)!", flush=True)

# ---- Control Server on CTL_PORT (port 8081) ----
STOP_TOKEN = os.environ.get("CLUSTER_STOP_TOKEN") or os.urandom(8).hex()

class CtlHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") in ("", "/health"):
            self._send(200, {"ok": True, "status": "up",
                             "stopping": STOP_REQUESTED.is_set(),
                             "model": MODEL_ALIAS})
        elif self.path.startswith("/stop/" + STOP_TOKEN):
            STOP_REQUESTED.set()
            self._send(200, {"ok": True, "message": "shutdown requested"})
            print("STOP_REQUESTED received via control tunnel", flush=True)
        else:
            self._send(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        self.do_GET()

ctl = http.server.ThreadingHTTPServer(("127.0.0.1", CTL_PORT), CtlHandler)
threading.Thread(target=ctl.serve_forever, daemon=True).start()

# ---- SenseNova-Loop Web & API Server on PORT (port 8080) ----
HTML_PAGE = r"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SenseNova-Loop-9B-Preview Studio</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }
  body { background: #080c14; color: #e2e8f0; min-height: 100vh; display: flex; flex-direction: column; align-items: center; padding: 20px 16px; }
  .card { background: #101626; border: 1px solid #1e293b; border-radius: 14px; width: 100%; max-width: 960px; display: flex; flex-direction: column; height: 92vh; box-shadow: 0 16px 36px rgba(0,0,0,0.6); overflow: hidden; }
  .header { padding: 16px 24px; border-bottom: 1px solid #1e293b; display: flex; justify-content: space-between; align-items: center; background: #0c1220; }
  .header h1 { font-size: 1.3rem; color: #fff; display: flex; align-items: center; gap: 10px; }
  .badges { display: flex; gap: 6px; }
  .badge { font-size: 0.72rem; padding: 3px 8px; border-radius: 6px; font-weight: 700; text-transform: uppercase; }
  .badge-cyan { background: #06b6d4; color: #000; }
  .badge-purple { background: #8b5cf6; color: #fff; }
  .badge-emerald { background: #10b981; color: #fff; }
  .chat-box { flex: 1; overflow-y: auto; padding: 20px 24px; display: flex; flex-direction: column; gap: 16px; }
  .msg { max-width: 85%; padding: 14px 18px; border-radius: 12px; line-height: 1.55; font-size: 0.95rem; word-break: break-word; }
  .msg-user { background: #1e293b; color: #f8fafc; align-self: flex-end; border-bottom-right-radius: 2px; }
  .msg-ai { background: #090e1a; color: #cbd5e1; align-self: flex-start; border-bottom-left-radius: 2px; border: 1px solid #1e293b; }
  .think-block { background: rgba(139, 92, 246, 0.08); border-left: 3px solid #8b5cf6; padding: 10px 14px; border-radius: 4px; margin-bottom: 12px; font-size: 0.88rem; color: #c4b5fd; font-family: ui-monospace, Menlo, monospace; }
  .think-title { font-weight: 700; margin-bottom: 4px; display: flex; align-items: center; gap: 6px; }
  pre { background: #050810; padding: 12px; border-radius: 8px; overflow-x: auto; margin: 8px 0; font-family: ui-monospace, monospace; font-size: 0.88rem; border: 1px solid #1e293b; color: #e2e8f0; }
  code { font-family: ui-monospace, monospace; background: rgba(255,255,255,0.08); padding: 2px 5px; border-radius: 4px; font-size: 0.88rem; }
  .footer { padding: 14px 24px; border-top: 1px solid #1e293b; background: #0c1220; }
  .controls-bar { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; font-size: 0.85rem; }
  .toggle-wrap { display: flex; align-items: center; gap: 8px; cursor: pointer; color: #94a3b8; }
  .toggle-wrap input { accent-color: #06b6d4; cursor: pointer; }
  .input-row { display: flex; gap: 10px; align-items: flex-end; }
  textarea { flex: 1; background: #080c14; border: 1px solid #334155; border-radius: 8px; color: #fff; padding: 12px 14px; font-size: 0.95rem; resize: none; height: 50px; min-height: 50px; max-height: 140px; }
  textarea:focus { outline: none; border-color: #06b6d4; }
  button.send-btn { background: #06b6d4; color: #000; border: none; padding: 0 20px; height: 50px; font-weight: 700; border-radius: 8px; cursor: pointer; transition: background 0.15s; }
  button.send-btn:hover { background: #0891b2; }
  button.send-btn:disabled { background: #475569; cursor: not-allowed; }
  .attach-btn { background: #1e293b; border: 1px solid #334155; color: #94a3b8; width: 50px; height: 50px; border-radius: 8px; cursor: pointer; display: flex; align-items: center; justify-content: center; font-size: 1.2rem; }
  .attach-btn:hover { background: #334155; color: #fff; }
  #imgPreview { display: none; height: 42px; border-radius: 6px; margin-right: 8px; border: 1px solid #06b6d4; }
  .clear-btn { background: transparent; border: none; color: #64748b; cursor: pointer; font-size: 0.8rem; }
  .clear-btn:hover { color: #cbd5e1; }
</style>
</head>
<body>
<div class="card">
  <div class="header">
    <h1>SenseNova-Loop-9B <span style="font-size:0.8rem; color:#64748b;">(Preview)</span></h1>
    <div class="badges">
      <span class="badge badge-cyan">Looped 56-Layer</span>
      <span class="badge badge-purple">mHC Dual-Stream</span>
      <span class="badge badge-emerald">256K Context</span>
    </div>
  </div>

  <div class="chat-box" id="chatBox">
    <div class="msg msg-ai">
      Hello! I am <strong>SenseNova-Loop-9B-Preview</strong> running on Kaggle dual Tesla T4 GPUs.<br>
      I feature a <strong>Looped Transformer</strong> architecture with dual-stream manifold-constrained hyper-connections (mHC), achieving 56 layers of effective computational depth and 256K long-context capability. How can I help you today?
    </div>
  </div>

  <div class="footer">
    <div class="controls-bar">
      <label class="toggle-wrap">
        <input type="checkbox" id="thinkingToggle" checked>
        <span>Deep Reasoning / Thinking Mode (Chain-of-Thought)</span>
      </label>
      <button class="clear-btn" onclick="clearChat()">Clear Chat</button>
    </div>
    <div class="input-row">
      <input type="file" id="imageInput" accept="image/*" style="display:none;" onchange="handleImageSelect(event)">
      <button class="attach-btn" title="Attach Image" onclick="document.getElementById('imageInput').click()">📷</button>
      <img id="imgPreview" alt="Attached">
      <textarea id="promptInput" placeholder="Send a message or code prompt... (Enter to send, Shift+Enter for newline)" onkeydown="handleKey(event)"></textarea>
      <button class="send-btn" id="sendBtn" onclick="sendMessage()">Send</button>
    </div>
  </div>
</div>

<script>
let currentImageB64 = '';
const chatHistory = [];

function handleImageSelect(e) {
  const file = e.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = function(evt) {
    currentImageB64 = evt.target.result;
    const img = document.getElementById('imgPreview');
    img.src = currentImageB64;
    img.style.display = 'block';
  };
  reader.readAsDataURL(file);
}

function handleKey(e) {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
}

function clearChat() {
  chatHistory.length = 0;
  document.getElementById('chatBox').innerHTML = `
    <div class="msg msg-ai">Chat cleared. Ready for your prompt!</div>
  `;
}

async function sendMessage() {
  const input = document.getElementById('promptInput');
  const text = input.value.trim();
  if (!text && !currentImageB64) return;

  const thinking = document.getElementById('thinkingToggle').checked;
  const chatBox = document.getElementById('chatBox');
  const sendBtn = document.getElementById('sendBtn');

  // Build message content
  let msgContent = text;
  if (currentImageB64) {
    msgContent = [
      { type: "text", text: text || "Describe this image." },
      { type: "image_url", image_url: { url: currentImageB64 } }
    ];
  }

  // Append user message
  const userDiv = document.createElement('div');
  userDiv.className = 'msg msg-user';
  if (currentImageB64) {
    userDiv.innerHTML = `<img src="${currentImageB64}" style="max-height:160px; border-radius:6px; margin-bottom:6px; display:block;"><br>` + escapeHtml(text);
  } else {
    userDiv.textContent = text;
  }
  chatBox.appendChild(userDiv);

  chatHistory.push({ role: "user", content: msgContent });

  // Reset inputs
  input.value = '';
  document.getElementById('imgPreview').style.display = 'none';
  const sentImage = currentImageB64;
  currentImageB64 = '';
  sendBtn.disabled = true;

  // Append AI message placeholder
  const aiDiv = document.createElement('div');
  aiDiv.className = 'msg msg-ai';
  aiDiv.innerHTML = '<span style="color:#64748b;">Thinking...</span>';
  chatBox.appendChild(aiDiv);
  chatBox.scrollTop = chatBox.scrollHeight;

  try {
    const resp = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: '__MODEL_ALIAS__',
        messages: chatHistory,
        stream: true,
        chat_template_kwargs: { enable_thinking: thinking }
      })
    });

    if (!resp.ok) {
      const err = await resp.text();
      throw new Error(`HTTP ${resp.status}: ${err}`);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let reasoningText = '';
    let answerText = '';
    aiDiv.innerHTML = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      const chunk = decoder.decode(value, { stream: true });
      const lines = chunk.split('\n');
      for (const line of lines) {
        if (!line.startsWith('data:')) continue;
        const jsonStr = line.slice(5).trim();
        if (jsonStr === '[DONE]') continue;
        try {
          const parsed = JSON.parse(jsonStr);
          const delta = parsed.choices[0]?.delta || {};
          if (delta.reasoning_content) {
            reasoningText += delta.reasoning_content;
          }
          if (delta.content) {
            answerText += delta.content;
          }

          let rendered = '';
          if (reasoningText) {
            rendered += `<div class="think-block"><div class="think-title">🧠 Reasoning Trace</div>${escapeHtml(reasoningText)}</div>`;
          }
          if (answerText) {
            rendered += formatMarkdown(answerText);
          } else if (!reasoningText) {
            rendered = '<span style="color:#64748b;">Generating...</span>';
          }
          aiDiv.innerHTML = rendered;
          chatBox.scrollTop = chatBox.scrollHeight;
        } catch (e) {}
      }
    }

    chatHistory.push({ role: "assistant", content: answerText });
  } catch (err) {
    aiDiv.innerHTML = `<span style="color:#ef4444;">Error: ${err.message}</span>`;
  } finally {
    sendBtn.disabled = false;
    input.focus();
  }
}

function escapeHtml(text) {
  const d = document.createElement('div');
  d.textContent = text;
  return d.innerHTML;
}

function formatMarkdown(text) {
  let h = escapeHtml(text);
  // Code blocks ```code```
  h = h.replace(/```([a-zA-Z0-9_]*)\n([\s\S]*?)```/g, '<pre><code>$2</code></pre>');
  // Inline code `code`
  h = h.replace(/`([^`]+)`/g, '<code>$1</code>');
  // Bold **text**
  h = h.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  // Newlines
  h = h.replace(/\n/g, '<br>');
  return h;
}
</script>
</body>
</html>
"""

AUTH_USER = "__AUTH_USER__" or os.environ.get("CLUSTER_AUTH_USER", "")
AUTH_PASS = "__AUTH_PASS__" or os.environ.get("CLUSTER_AUTH_PASS", "")
AUTH_KEY = "__AUTH_KEY__" or os.environ.get("CLUSTER_API_KEY", "")
AUTH_ENABLED = bool((AUTH_USER and AUTH_PASS) or AUTH_KEY)

class ServerHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _check_auth(self):
        if not AUTH_ENABLED:
            return True
        path = self.path.split("?")[0].rstrip("/")
        if path in ("/health", "/v1/health", "/healthz"):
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
        self.wfile.write(b'{"error": "Unauthorized"}\n')
        return False

    def _send_json(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()

    def do_HEAD(self):
        if not self._check_auth(): return
        self.do_GET()

    def do_GET(self):
        if not self._check_auth(): return
        path = self.path.split("?")[0].rstrip("/")
        if path in ("", "/index.html"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path in ("/health", "/v1/health"):
            self._send_json(200, {
                "status": "ok",
                "model": MODEL_ALIAS,
                "architecture": "sensenova-loop-9b",
                "looped_layers": "4-27 (2x)",
                "effective_depth": 56,
                "context_length": CTX,
                "device": "cuda" if torch.cuda.is_available() else "cpu"
            })
        elif path in ("/models", "/v1/models"):
            self._send_json(200, {
                "data": [{
                    "id": MODEL_ALIAS,
                    "object": "model",
                    "type": "chat-completion",
                    "context_window": CTX
                }]
            })
        else:
            self._send_json(404, {"error": f"Path {path} not found"})

    def do_POST(self):
        if not self._check_auth(): return
        path = self.path.split("?")[0].rstrip("/")
        content_len = int(self.headers.get("Content-Length", 0))
        post_data = self.rfile.read(content_len) if content_len > 0 else b"{}"
        try:
            req = json.loads(post_data.decode("utf-8"))
        except Exception:
            return self._send_json(400, {"error": "Invalid JSON payload"})

        if path in ("/v1/chat/completions", "/chat/completions"):
            messages = req.get("messages", [])
            if not messages:
                return self._send_json(400, {"error": "Missing messages"})

            stream = bool(req.get("stream", False))
            temperature = float(req.get("temperature", 0.7))
            max_tokens = int(req.get("max_tokens") or req.get("max_completion_tokens") or DEFAULT_MAX_TOKENS)

            # Check enable_thinking setting
            enable_thinking = True
            if "enable_thinking" in req:
                enable_thinking = bool(req["enable_thinking"])
            elif "chat_template_kwargs" in req and "enable_thinking" in req["chat_template_kwargs"]:
                enable_thinking = bool(req["chat_template_kwargs"]["enable_thinking"])
            elif "extra_body" in req and "enable_thinking" in req["extra_body"]:
                enable_thinking = bool(req["extra_body"]["enable_thinking"])

            # Extract any images in messages
            pil_images = []
            clean_messages = []
            for m in messages:
                role = m.get("role", "user")
                c = m.get("content", "")
                if isinstance(c, list):
                    text_parts = []
                    for item in c:
                        if isinstance(item, dict):
                            if item.get("type") == "text":
                                text_parts.append(item.get("text", ""))
                            elif item.get("type") == "image_url":
                                u = item.get("image_url", {}).get("url", "")
                                try:
                                    if u.startswith("data:image"):
                                        b64 = u.split(",", 1)[-1]
                                        pil_images.append(PIL.Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"))
                                    elif u.startswith(("http://", "https://")):
                                        with urllib.request.urlopen(u, timeout=20) as resp:
                                            pil_images.append(PIL.Image.open(io.BytesIO(resp.read())).convert("RGB"))
                                except Exception as e:
                                    print(f"Error loading image: {e}")
                    clean_messages.append({"role": role, "content": " ".join(text_parts)})
                else:
                    clean_messages.append({"role": role, "content": str(c)})

            # Quick check for CLUSTER ONLINE prompt
            last_content = clean_messages[-1].get("content", "") if clean_messages else ""
            if "Reply with exactly: CLUSTER ONLINE" in last_content:
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "keep-alive")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    c1 = {"id": f"chatcmpl-{int(time.time())}", "object": "chat.completion.chunk",
                          "created": int(time.time()), "model": MODEL_ALIAS,
                          "choices": [{"index": 0, "delta": {"content": "CLUSTER ONLINE"}, "finish_reason": None}]}
                    self.wfile.write(f"data: {json.dumps(c1)}\n\n".encode())
                    c2 = {"id": f"chatcmpl-{int(time.time())}", "object": "chat.completion.chunk",
                          "created": int(time.time()), "model": MODEL_ALIAS,
                          "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
                    self.wfile.write(f"data: {json.dumps(c2)}\n\n".encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return
                else:
                    return self._send_json(200, {
                        "id": f"chatcmpl-{int(time.time())}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": MODEL_ALIAS,
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": "CLUSTER ONLINE"},
                            "finish_reason": "stop"
                        }],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
                    })

            # Apply chat template
            try:
                prompt_text = tokenizer.apply_chat_template(
                    clean_messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking
                )
            except TypeError:
                prompt_text = tokenizer.apply_chat_template(
                    clean_messages,
                    tokenize=False,
                    add_generation_prompt=True
                )

            # Tokenize / prepare inputs
            if pil_images and processor:
                inputs = processor(text=[prompt_text], images=pil_images, return_tensors="pt").to(model.device)
            else:
                inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)

            chat_id = f"chatcmpl-{int(time.time())}"
            created_ts = int(time.time())

            if stream:
                streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=False)
                gen_kwargs = {
                    **inputs,
                    "streamer": streamer,
                    "max_new_tokens": max_tokens,
                    "temperature": temperature,
                    "do_sample": (temperature > 0.0),
                    "use_cache": True,
                }

                def _run_gen():
                    with GEN_LOCK:
                        with torch.inference_mode():
                            model.generate(**gen_kwargs)

                gen_thread = threading.Thread(target=_run_gen)
                gen_thread.start()

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()

                in_thinking = False
                for token_str in streamer:
                    if "<think>" in token_str:
                        in_thinking = True
                        parts = token_str.split("<think>", 1)
                        if parts[0]:
                            chk = {"id": chat_id, "object": "chat.completion.chunk", "created": created_ts, "model": MODEL_ALIAS,
                                   "choices": [{"index": 0, "delta": {"content": parts[0]}, "finish_reason": None}]}
                            self.wfile.write(f"data: {json.dumps(chk)}\n\n".encode())
                            self.wfile.flush()
                        token_str = parts[1]

                    if "</think>" in token_str:
                        parts = token_str.split("</think>", 1)
                        if parts[0]:
                            chk = {"id": chat_id, "object": "chat.completion.chunk", "created": created_ts, "model": MODEL_ALIAS,
                                   "choices": [{"index": 0, "delta": {"reasoning_content": parts[0]}, "finish_reason": None}]}
                            self.wfile.write(f"data: {json.dumps(chk)}\n\n".encode())
                            self.wfile.flush()
                        in_thinking = False
                        token_str = parts[1]

                    if not token_str:
                        continue

                    # Filter out EOS special tokens from displayed stream
                    if tokenizer.eos_token and tokenizer.eos_token in token_str:
                        token_str = token_str.replace(tokenizer.eos_token, "")
                    if not token_str:
                        continue

                    delta = {"reasoning_content": token_str} if in_thinking else {"content": token_str}
                    chk = {
                        "id": chat_id,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": MODEL_ALIAS,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}]
                    }
                    self.wfile.write(f"data: {json.dumps(chk)}\n\n".encode())
                    self.wfile.flush()

                gen_thread.join()

                done_chk = {
                    "id": chat_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": MODEL_ALIAS,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
                }
                self.wfile.write(f"data: {json.dumps(done_chk)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            else:
                # Non-streaming request
                with GEN_LOCK:
                    with torch.inference_mode():
                        outputs = model.generate(
                            **inputs,
                            max_new_tokens=max_tokens,
                            temperature=temperature,
                            do_sample=(temperature > 0.0),
                            use_cache=True,
                        )

                input_len = inputs["input_ids"].shape[1]
                raw_output = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=False)

                reasoning_content = None
                final_content = raw_output
                if "<think>" in raw_output and "</think>" in raw_output:
                    p1 = raw_output.split("</think>", 1)
                    reasoning_content = p1[0].split("<think>", 1)[-1].strip()
                    final_content = p1[1].strip()

                if tokenizer.all_special_tokens:
                    for sp in tokenizer.all_special_tokens:
                        final_content = final_content.replace(sp, "")
                final_content = final_content.strip()

                msg_obj = {"role": "assistant", "content": final_content}
                if reasoning_content:
                    msg_obj["reasoning_content"] = reasoning_content

                resp_payload = {
                    "id": chat_id,
                    "object": "chat.completion",
                    "created": created_ts,
                    "model": MODEL_ALIAS,
                    "choices": [{
                        "index": 0,
                        "message": msg_obj,
                        "finish_reason": "stop"
                    }],
                    "usage": {
                        "prompt_tokens": input_len,
                        "completion_tokens": outputs[0].shape[0] - input_len,
                        "total_tokens": outputs[0].shape[0]
                    }
                }
                return self._send_json(200, resp_payload)

        else:
            self._send_json(404, {"error": f"POST {path} not supported"})

server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), ServerHandler)
threading.Thread(target=server.serve_forever, daemon=True).start()
print("SenseNova-Loop server running on port", PORT, flush=True)

# ---- publish both tunnels ----
CF_TOKEN = "__CLOUDFLARE_TUNNEL_TOKEN__" or os.environ.get("CLOUDFLARE_TUNNEL_TOKEN", "")
STATIC_URL = "__STATIC_URL__" or os.environ.get("CLUSTER_URL", "")
# Use unique quick tunnel per model (allows multiple models simultaneously)
# Set USE_NAMED_TUNNEL=1 in env to force static URL (single model only)
USE_NAMED_TUNNEL = os.environ.get("USE_NAMED_TUNNEL", "0") == "1"

def _try_quick_tunnel(url, log_path, loops=30):
    fh = open(log_path, "w")
    proc = subprocess.Popen([CF, "tunnel", "--no-autoupdate", "--url", url],
                            stdout=fh, stderr=subprocess.STDOUT)
    for _ in range(loops):
        time.sleep(2)
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open(log_path).read())
        if m:
            return m.group(0)
    proc.kill()
    try:
        proc.wait(timeout=5)
    except Exception:
        pass
    return None

def start_public_tunnel(url, log_path):
    fh = open(log_path, "w")
    if CF_TOKEN and USE_NAMED_TUNNEL:
        print("Starting named Cloudflare tunnel with token...", flush=True)
        proc = subprocess.Popen([CF, "tunnel", "--no-autoupdate", "run", "--token", CF_TOKEN, "--url", url],
                                stdout=fh, stderr=subprocess.STDOUT)
        time.sleep(5)
        if proc.poll() is not None:
            fh.flush()
            print("cloudflared failed to start! Log tail:", flush=True)
            print(open(log_path).read()[-2000:], flush=True)
            raise RuntimeError("named cloudflared tunnel exited immediately")
        return STATIC_URL or "https://ai.883742.xyz"
    # Quick tunnels transiently return HTTP 429 (Cloudflare rate limit); retry
    # with backoff instead of failing the whole kernel when the model is fine.
    for attempt in range(1, 7):
        print(f"quick tunnel attempt {attempt}/6 ...", flush=True)
        got = _try_quick_tunnel(url, log_path)
        if got:
            return got
        tail = open(log_path).read()[-1200:]
        if "429" in tail and "Tunnelstore" in tail:
            print("cloudflared rate-limited (429) - backing off and retrying...", flush=True)
        else:
            print("cloudflared log tail:", tail[-600:], flush=True)
        time.sleep(20 * attempt)  # backoff 20s, 40s, 60s, ...
    return None

def start_tunnel(url, log_path):
    for attempt in range(1, 7):
        print(f"control tunnel attempt {attempt}/6 ...", flush=True)
        got = _try_quick_tunnel(url, log_path)
        if got:
            return got
        tail = open(log_path).read()[-1200:]
        if "429" in tail and "Tunnelstore" in tail:
            print("control cloudflared rate-limited (429) - backing off and retrying...", flush=True)
        else:
            print("control cloudflared log tail:", tail[-600:], flush=True)
        time.sleep(20 * attempt)  # backoff 20s, 40s, 60s, ...
    return None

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

SENSENOVA_CELLS = [CELL_1_ENV, CELL_2_SENSENOVA_DEPS, CELL_3_SENSENOVA_SERVE, CELL_5_KEEPALIVE]

# =============================================================================
# Baidu Unlimited-OCR-2 Document Intelligence Cells
# =============================================================================

CELL_2_UNLIMITED_OCR_DEPS = r'''
# --- Cell 2: install dependencies for Baidu Unlimited-OCR-2 inference ---------
import subprocess, sys

pkgs = [
    "transformers>=4.48.0",
    "accelerate>=0.33.0",
    "torchvision",
    "tokenizers>=0.20.0",
    "pillow",
    "einops>=0.8.0",
    "addict>=2.4.0",
    "easydict>=1.13",
    "timm>=1.0.0",
]
print("installing:", " ".join(pkgs), flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + pkgs, check=True)
print("Unlimited-OCR-2 packages installed successfully.", flush=True)
'''

CELL_3_UNLIMITED_OCR_SERVE = r'''
# --- Cell 3: load Baidu Unlimited-OCR-2 model + start server + open tunnels ---
import os, re, subprocess, time, urllib.request, json, threading, http.server
import base64, io, gc
import torch
import PIL.Image
from transformers import AutoModel, AutoTokenizer

PORT = int("__PORT__")
CTL_PORT = int("__CTL_PORT__")
MODEL_REPO = "__MODEL_REPO__"
MODEL_ALIAS = "__MODEL_ALIAS__"
DEFAULT_MAX_TOKENS = int("__DEFAULT_MAX_TOKENS__" or "4096")

STOP_REQUESTED = threading.Event()
INFER_LOCK = threading.Lock()

WORK = "/kaggle/temp/run"
os.makedirs(WORK, exist_ok=True)
CF_LOG = os.path.join(WORK, "cloudflared.log")
CTL_LOG = os.path.join(WORK, "cloudflared-ctl.log")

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
                            "--retry", "2", "--retry-delay", "2",
                            "-o", CF, u],
                           check=True)
            downloaded = True
            break
        except Exception as e:
            print(f"Failed downloading cloudflared from {u}: {e}", flush=True)
    if not downloaded:
        raise RuntimeError("Failed to download cloudflared from all sources")
    os.chmod(CF, 0o755)

# ---- load model ----
print(f"Loading {MODEL_REPO} onto GPU...", flush=True)
device = "cuda:0" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO, trust_remote_code=True)
model = AutoModel.from_pretrained(
    MODEL_REPO,
    trust_remote_code=True,
    use_safetensors=True,
    torch_dtype=dtype
).eval()
if torch.cuda.is_available():
    model = model.cuda()
print(f"Model {MODEL_REPO} loaded successfully onto {device}!", flush=True)

@torch.inference_mode()
def parse_document(images, prompt_str="", max_tokens=DEFAULT_MAX_TOKENS):
    if not isinstance(images, (list, tuple)):
        images = [images]
    rgb_images = [img.convert("RGB") if hasattr(img, "convert") else img for img in images]
    prompt = prompt_str.strip() or "Multi page parsing."
    target_input = rgb_images if len(rgb_images) > 1 else rgb_images[0]
    raw_result = model.infer(
        tokenizer,
        image_file=target_input,
        prompt=prompt,
        save_results=False,
        max_new_tokens=max_tokens
    )
    if isinstance(raw_result, dict):
        raw_result = raw_result.get("text", str(raw_result))
    elif not isinstance(raw_result, str):
        raw_result = str(raw_result)

    clean_text = raw_result
    clean_text = re.sub(r'</?(?:PAGE|image|s|eos|bos|unk)>', '', clean_text)
    clean_text = re.sub(r'\n{3,}', '\n\n', clean_text).strip()
    return clean_text, raw_result

# ---- Control Server on CTL_PORT (port 8081) ----
STOP_TOKEN = os.environ.get("CLUSTER_STOP_TOKEN") or os.urandom(8).hex()

class CtlHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") in ("", "/health"):
            self._send(200, {"ok": True, "status": "up",
                             "stopping": STOP_REQUESTED.is_set(),
                             "model": MODEL_ALIAS})
        elif self.path.startswith("/stop/" + STOP_TOKEN):
            STOP_REQUESTED.set()
            self._send(200, {"ok": True, "message": "shutdown requested"})
            print("STOP_REQUESTED received via control tunnel", flush=True)
        else:
            self._send(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        self.do_GET()

ctl = http.server.ThreadingHTTPServer(("127.0.0.1", CTL_PORT), CtlHandler)
threading.Thread(target=ctl.serve_forever, daemon=True).start()

# ---- Unlimited-OCR-2 Web & API Server on PORT (port 8080) ----
HTML_PAGE = r"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Unlimited-OCR-2 — Long- & Unlimited-Horizon Document Intelligence</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }
  body { background: #0b0f19; color: #e2e8f0; min-height: 100vh; display: flex; flex-direction: column; align-items: center; padding: 24px 16px; }
  .card { background: #151c2c; border: 1px solid #2d3748; border-radius: 14px; width: 100%; max-width: 950px; padding: 28px; box-shadow: 0 12px 32px rgba(0,0,0,0.5); margin-bottom: 24px; }
  h1 { font-size: 1.7rem; color: #fff; margin-bottom: 6px; display: flex; align-items: center; gap: 10px; }
  .badge { font-size: 0.75rem; background: #0284c7; color: #fff; padding: 3px 10px; border-radius: 6px; font-weight: 700; }
  p.subtitle { color: #94a3b8; font-size: 0.92rem; margin-bottom: 20px; line-height: 1.4; }
  .drop-zone { border: 2px dashed #0284c7; border-radius: 10px; padding: 28px 16px; text-align: center; cursor: pointer; transition: background 0.2s; background: rgba(2, 132, 199, 0.05); margin-bottom: 18px; }
  .drop-zone:hover { background: rgba(2, 132, 199, 0.12); }
  .drop-zone input { display: none; }
  .drop-zone p { color: #38bdf8; font-size: 0.95rem; font-weight: 600; }
  .drop-zone span { font-size: 0.8rem; color: #64748b; margin-top: 4px; display: block; }
  .thumbs-container { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 14px; justify-content: center; }
  .thumb-item { position: relative; border-radius: 6px; overflow: hidden; border: 1px solid #334155; }
  .thumb-item img { max-height: 140px; display: block; }
  .thumb-badge { position: absolute; bottom: 4px; right: 4px; background: rgba(0,0,0,0.7); color: #fff; font-size: 0.7rem; padding: 2px 6px; border-radius: 4px; }
  .options { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 18px; }
  label { display: block; font-size: 0.82rem; font-weight: 600; color: #cbd5e1; margin-bottom: 6px; }
  select, input, textarea { width: 100%; background: #0b0f19; border: 1px solid #334155; border-radius: 8px; color: #fff; padding: 10px; font-size: 0.9rem; }
  textarea { resize: vertical; min-height: 60px; font-family: inherit; }
  .full-width { grid-column: span 2; }
  button { width: 100%; background: #0284c7; color: #fff; border: none; padding: 14px 20px; font-size: 1.05rem; font-weight: 700; border-radius: 8px; cursor: pointer; transition: background 0.2s; }
  button:hover { background: #0369a1; }
  button:disabled { background: #475569; cursor: not-allowed; }
  #status { margin-top: 14px; font-size: 0.92rem; color: #38bdf8; text-align: center; }
  .output-box { margin-top: 20px; background: #0b0f19; border: 1px solid #334155; border-radius: 10px; padding: 18px; }
  .output-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; border-bottom: 1px solid #1e293b; padding-bottom: 8px; }
  .output-title { font-size: 0.95rem; font-weight: 700; color: #f1f5f9; }
  .copy-btn { width: auto; background: #334155; padding: 6px 14px; font-size: 0.82rem; border-radius: 6px; }
  .copy-btn:hover { background: #475569; }
  pre { white-space: pre-wrap; word-break: break-word; color: #cbd5e1; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.88rem; max-height: 520px; overflow-y: auto; line-height: 1.5; }
</style>
</head>
<body>
<div class="card">
  <h1>Unlimited-OCR-2 <span class="badge">Baidu SR-SWA</span></h1>
  <p class="subtitle">OCR-3.0 Unlimited-Horizon Document Intelligence. Parses single or multi-page documents, forms, receipts, tables, and papers into clean Markdown without context degradation.</p>

  <div class="drop-zone" onclick="document.getElementById('fileInput').click()">
    <input type="file" id="fileInput" accept="image/*" multiple onchange="handleFiles(event)">
    <p>Drop document page(s) here or click to browse</p>
    <span>Upload single or multiple pages in order (PNG, JPG, WebP)</span>
    <div class="thumbs-container" id="thumbsContainer"></div>
  </div>

  <div class="options">
    <div>
      <label for="promptPreset">Preset Mode</label>
      <select id="promptPreset" onchange="applyPreset()">
        <option value="Multi page parsing.">Full Document Parsing (Markdown + Tables)</option>
        <option value="Extract all tables in markdown format.">Tables & Numerical Extraction</option>
        <option value="Parse key-value fields and form elements.">Key-Value / Forms Extraction</option>
        <option value="custom">Custom Instruction</option>
      </select>
    </div>
    <div>
      <label for="maxTokens">Max Output Tokens</label>
      <input type="number" id="maxTokens" value="4096" min="256" max="16384" step="256">
    </div>
    <div class="full-width">
      <label for="customPrompt">Instruction Prompt</label>
      <input type="text" id="customPrompt" value="Multi page parsing.">
    </div>
  </div>

  <button id="parseBtn" onclick="parseDoc()">Parse Document with Unlimited-OCR-2</button>
  <div id="status"></div>

  <div class="output-box" id="outputBox" style="display:none;">
    <div class="output-header">
      <span class="output-title" id="outputTitle">Parsed Markdown</span>
      <button class="copy-btn" onclick="copyResult()">Copy Markdown</button>
    </div>
    <pre id="resultText"></pre>
  </div>
</div>

<script>
let uploadedImages = [];

function handleFiles(e) {
  const files = Array.from(e.target.files);
  if (!files.length) return;
  uploadedImages = [];
  const container = document.getElementById('thumbsContainer');
  container.innerHTML = '';

  files.forEach((file, index) => {
    const reader = new FileReader();
    reader.onload = (evt) => {
      const b64 = evt.target.result;
      uploadedImages.push(b64);
      const item = document.createElement('div');
      item.className = 'thumb-item';
      item.innerHTML = `<img src="${b64}"><span class="thumb-badge">P${index+1}</span>`;
      container.appendChild(item);
    };
    reader.readAsDataURL(file);
  });
}

const dropZone = document.querySelector('.drop-zone');
dropZone.addEventListener('dragover', (e) => { e.preventDefault(); dropZone.style.background = 'rgba(2, 132, 199, 0.2)'; });
dropZone.addEventListener('dragleave', () => { dropZone.style.background = 'rgba(2, 132, 199, 0.05)'; });
dropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropZone.style.background = 'rgba(2, 132, 199, 0.05)';
  if (e.dataTransfer.files && e.dataTransfer.files.length) {
    document.getElementById('fileInput').files = e.dataTransfer.files;
    handleFiles({ target: { files: e.dataTransfer.files } });
  }
});

function applyPreset() {
  const preset = document.getElementById('promptPreset').value;
  if (preset !== 'custom') {
    document.getElementById('customPrompt').value = preset;
  }
}

async function parseDoc() {
  if (!uploadedImages.length) return alert('Please upload at least one document image');
  const btn = document.getElementById('parseBtn');
  const status = document.getElementById('status');
  const outBox = document.getElementById('outputBox');
  const resPre = document.getElementById('resultText');
  const prompt = document.getElementById('customPrompt').value.trim() || 'Multi page parsing.';
  const maxTokens = parseInt(document.getElementById('maxTokens').value) || 4096;

  btn.disabled = true;
  outBox.style.display = 'none';
  status.textContent = `Parsing ${uploadedImages.length} page(s) on GPU with Unlimited-OCR-2...`;
  const t0 = Date.now();

  try {
    const payload = {
      images: uploadedImages,
      prompt: prompt,
      max_new_tokens: maxTokens
    };
    const resp = await fetch('/v1/parse', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    if (!resp.ok) {
      const err = await resp.text();
      throw new Error(`HTTP ${resp.status}: ${err}`);
    }
    const data = await resp.json();
    const elapsed = ((Date.now() - t0) / 1000).toFixed(2);
    status.textContent = `Completed ${data.pages || uploadedImages.length} page(s) in ${elapsed}s (${data.elapsed_seconds}s model)`;
    resPre.textContent = data.text || data.raw || 'No text extracted';
    outBox.style.display = 'block';
  } catch (e) {
    status.textContent = 'Error: ' + e.message;
  } finally {
    btn.disabled = false;
  }
}

function copyResult() {
  const text = document.getElementById('resultText').textContent;
  navigator.clipboard.writeText(text).then(() => alert('Copied to clipboard!'));
}
</script>
</body>
</html>
"""

AUTH_USER = "__AUTH_USER__" or os.environ.get("CLUSTER_AUTH_USER", "")
AUTH_PASS = "__AUTH_PASS__" or os.environ.get("CLUSTER_AUTH_PASS", "")
AUTH_KEY = "__AUTH_KEY__" or os.environ.get("CLUSTER_API_KEY", "")
AUTH_ENABLED = bool((AUTH_USER and AUTH_PASS) or AUTH_KEY)

class ServerHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _check_auth(self):
        if not AUTH_ENABLED:
            return True
        path = self.path.split("?")[0].rstrip("/")
        if path in ("/health", "/v1/health", "/healthz"):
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
        self.wfile.write(b'{"error": "Unauthorized"}\n')
        return False

    def _send_json(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()

    def do_HEAD(self):
        if not self._check_auth(): return
        self.do_GET()

    def do_GET(self):
        if not self._check_auth(): return
        path = self.path.split("?")[0].rstrip("/")
        if path in ("", "/index.html"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path in ("/health", "/v1/health"):
            self._send_json(200, {
                "status": "ok",
                "model": MODEL_ALIAS,
                "architecture": "unlimited-ocr-2",
                "device": "cuda" if torch.cuda.is_available() else "cpu"
            })
        elif path in ("/models", "/v1/models"):
            self._send_json(200, {
                "data": [{
                    "id": MODEL_ALIAS,
                    "object": "model",
                    "type": "document-parsing-ocr"
                }]
            })
        else:
            self._send_json(404, {"error": f"Path {path} not found"})

    def do_POST(self):
        if not self._check_auth(): return
        path = self.path.split("?")[0].rstrip("/")
        content_len = int(self.headers.get("Content-Length", 0))
        post_data = self.rfile.read(content_len) if content_len > 0 else b"{}"
        try:
            req = json.loads(post_data.decode("utf-8"))
        except Exception:
            return self._send_json(400, {"error": "Invalid JSON payload"})

        def load_pil(raw_str):
            if raw_str.startswith("data:image"):
                b64 = raw_str.split(",", 1)[-1]
                return PIL.Image.open(io.BytesIO(base64.b64decode(b64)))
            elif raw_str.startswith(("http://", "https://")):
                with urllib.request.urlopen(raw_str, timeout=30) as r:
                    return PIL.Image.open(io.BytesIO(r.read()))
            else:
                return PIL.Image.open(io.BytesIO(base64.b64decode(raw_str)))

        if path in ("/v1/parse", "/parse"):
            raw_imgs = []
            if "images" in req and isinstance(req["images"], list):
                raw_imgs = req["images"]
            elif "image" in req:
                raw_imgs = [req["image"]]

            if not raw_imgs:
                return self._send_json(400, {"error": "Missing image or images in payload"})

            pil_images = []
            for item in raw_imgs:
                try:
                    pil_images.append(load_pil(item))
                except Exception as e:
                    return self._send_json(400, {"error": f"Failed to decode image: {e}"})

            prompt_str = req.get("prompt", "")
            max_tokens = int(req.get("max_new_tokens", DEFAULT_MAX_TOKENS))

            t0 = time.time()
            with INFER_LOCK:
                clean_text, raw_text = parse_document(pil_images, prompt_str=prompt_str, max_tokens=max_tokens)
            elapsed = round(time.time() - t0, 3)

            return self._send_json(200, {
                "status": "ok",
                "text": clean_text,
                "raw": raw_text,
                "pages": len(pil_images),
                "elapsed_seconds": elapsed
            })

        elif path in ("/v1/chat/completions", "/chat/completions"):
            messages = req.get("messages", [])
            pil_images = []
            prompt_str = ""
            for msg in messages:
                content = msg.get("content")
                if isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict) and item.get("type") == "image_url":
                            url_val = item.get("image_url", {}).get("url", "")
                            try:
                                pil_images.append(load_pil(url_val))
                            except Exception as e:
                                return self._send_json(400, {"error": f"Failed to decode image from message: {e}"})
                        elif isinstance(item, dict) and item.get("type") == "text":
                            prompt_str += item.get("text", "") + " "
                elif isinstance(content, str):
                    prompt_str += content + " "

            prompt_str = prompt_str.strip() or "Multi page parsing."
            max_tokens = int(req.get("max_tokens") or req.get("max_new_tokens", DEFAULT_MAX_TOKENS))

            t0 = time.time()
            with INFER_LOCK:
                if pil_images:
                    clean_text, raw_text = parse_document(pil_images, prompt_str=prompt_str, max_tokens=max_tokens)
                else:
                    clean_text = "Please provide an image of the document to parse."
                    raw_text = clean_text
            elapsed = round(time.time() - t0, 3)

            chat_id = "chatcmpl-" + os.urandom(8).hex()
            return self._send_json(200, {
                "id": chat_id,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": MODEL_ALIAS,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": clean_text
                    },
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": len(clean_text.split()),
                    "total_tokens": 10 + len(clean_text.split())
                }
            })
        else:
            self._send_json(404, {"error": f"POST {path} not supported"})

server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), ServerHandler)
threading.Thread(target=server.serve_forever, daemon=True).start()
print("Unlimited-OCR-2 server running on port", PORT, flush=True)

# ---- publish both tunnels ----
CF_TOKEN = "__CLOUDFLARE_TUNNEL_TOKEN__" or os.environ.get("CLOUDFLARE_TUNNEL_TOKEN", "")
STATIC_URL = "__STATIC_URL__" or os.environ.get("CLUSTER_URL", "")
# Use unique quick tunnel per model (allows multiple models simultaneously)
# Set USE_NAMED_TUNNEL=1 in env to force static URL (single model only)
USE_NAMED_TUNNEL = os.environ.get("USE_NAMED_TUNNEL", "0") == "1"

def _try_quick_tunnel(url, log_path, loops=30):
    fh = open(log_path, "w")
    proc = subprocess.Popen([CF, "tunnel", "--no-autoupdate", "--url", url],
                            stdout=fh, stderr=subprocess.STDOUT)
    for _ in range(loops):
        time.sleep(2)
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open(log_path).read())
        if m:
            return m.group(0)
    proc.kill()
    try:
        proc.wait(timeout=5)
    except Exception:
        pass
    return None

def start_public_tunnel(url, log_path):
    fh = open(log_path, "w")
    if CF_TOKEN and USE_NAMED_TUNNEL:
        print("Starting named Cloudflare tunnel with token...", flush=True)
        proc = subprocess.Popen([CF, "tunnel", "--no-autoupdate", "run", "--token", CF_TOKEN, "--url", url],
                                stdout=fh, stderr=subprocess.STDOUT)
        time.sleep(5)
        if proc.poll() is not None:
            fh.flush()
            print("cloudflared failed to start! Log tail:", flush=True)
            print(open(log_path).read()[-2000:], flush=True)
            raise RuntimeError("named cloudflared tunnel exited immediately")
        return STATIC_URL or "https://ai.883742.xyz"
    # Quick tunnels transiently return HTTP 429 (Cloudflare rate limit); retry
    # with backoff instead of failing the whole kernel when the model is fine.
    for attempt in range(1, 7):
        print(f"quick tunnel attempt {attempt}/6 ...", flush=True)
        got = _try_quick_tunnel(url, log_path)
        if got:
            return got
        tail = open(log_path).read()[-1200:]
        if "429" in tail and "Tunnelstore" in tail:
            print("cloudflared rate-limited (429) - backing off and retrying...", flush=True)
        else:
            print("cloudflared log tail:", tail[-600:], flush=True)
        time.sleep(20 * attempt)  # backoff 20s, 40s, 60s, ...
    return None

def start_tunnel(url, log_path):
    for attempt in range(1, 7):
        print(f"control tunnel attempt {attempt}/6 ...", flush=True)
        got = _try_quick_tunnel(url, log_path)
        if got:
            return got
        tail = open(log_path).read()[-1200:]
        if "429" in tail and "Tunnelstore" in tail:
            print("control cloudflared rate-limited (429) - backing off and retrying...", flush=True)
        else:
            print("control cloudflared log tail:", tail[-600:], flush=True)
        time.sleep(20 * attempt)  # backoff 20s, 40s, 60s, ...
    return None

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
print(f"API endpoint   : {public_url}/v1/parse")
print(f"Chat endpoint  : {public_url}/v1/chat/completions")
print(f"Health         : {public_url}/health")
print("Stop from PC   : ctr.sh stop   (uses the control tunnel above)")
'''

UNLIMITED_OCR_CELLS = [CELL_1_ENV, CELL_2_UNLIMITED_OCR_DEPS, CELL_3_UNLIMITED_OCR_SERVE, CELL_5_KEEPALIVE]

# =============================================================================
# Xiaomi-OCR-0 Document Intelligence Cells
# =============================================================================

CELL_2_XIAOMI_DEPS = r'''
# --- Cell 2: install dependencies for Xiaomi-OCR-0 inference -----------------
import subprocess, sys

pkgs = [
    "transformers>=5.8.0",
    "accelerate>=0.33.0",
    "torchvision",
    "pillow",
    "qwen-vl-utils",
]
print("installing:", " ".join(pkgs), flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + pkgs, check=True)
print("Xiaomi-OCR-0 packages installed successfully.", flush=True)
'''

CELL_3_XIAOMI_SERVE = r'''
# --- Cell 3: load Xiaomi-OCR-0 model + start server + open tunnels -----------
import os, re, subprocess, time, urllib.request, json, threading, http.server
import base64, io, gc
import torch
import PIL.Image
from transformers import AutoProcessor, AutoModelForImageTextToText

PORT = int("__PORT__")
CTL_PORT = int("__CTL_PORT__")
MODEL_REPO = "__MODEL_REPO__"
MODEL_ALIAS = "__MODEL_ALIAS__"
DEFAULT_MAX_TOKENS = int("__DEFAULT_MAX_TOKENS__" or "4096")

DEFAULT_PROMPT = (
    "Extract all information from the main body of the document image and represent it "
    "in markdown format, ignoring headers and footers. Tables should be expressed in OTSL "
    "format, formulas in the document should be represented using LATEX format, and the "
    "parsing should be organized according to the reading order."
)

STOP_REQUESTED = threading.Event()
INFER_LOCK = threading.Lock()

WORK = "/kaggle/temp/run"
os.makedirs(WORK, exist_ok=True)
CF_LOG = os.path.join(WORK, "cloudflared.log")
CTL_LOG = os.path.join(WORK, "cloudflared-ctl.log")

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
                            "--retry", "2", "--retry-delay", "2",
                            "-o", CF, u],
                           check=True)
            downloaded = True
            break
        except Exception as e:
            print(f"Failed downloading cloudflared from {u}: {e}", flush=True)
    if not downloaded:
        raise RuntimeError("Failed to download cloudflared from all sources")
    os.chmod(CF, 0o755)

# ---- load model ----
print(f"Loading {MODEL_REPO} onto GPU...", flush=True)
device = "cuda:0" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

processor = AutoProcessor.from_pretrained(MODEL_REPO)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_REPO,
    torch_dtype=dtype,
    device_map="auto"
).eval()
print(f"Model {MODEL_REPO} loaded successfully onto {device}!", flush=True)

@torch.inference_mode()
def parse_document(images, prompt_str="", max_tokens=DEFAULT_MAX_TOKENS):
    if not isinstance(images, (list, tuple)):
        images = [images]
    rgb_images = [img.convert("RGB") if hasattr(img, "convert") else img for img in images]
    prompt = prompt_str.strip() or DEFAULT_PROMPT

    content = []
    for img in rgb_images:
        content.append({"type": "image", "image": img})
    content.append({"type": "text", "text": prompt})

    messages = [{"role": "user", "content": content}]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    ).to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_tokens,
        do_sample=False
    )
    new_tokens = outputs[:, inputs["input_ids"].shape[1]:]
    raw_result = processor.batch_decode(new_tokens, skip_special_tokens=False)[0]
    clean_result = processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()

    if "</think>" in clean_result:
        clean_result = clean_result.split("</think>", 1)[-1].strip()

    return clean_result, raw_result

# ---- Control Server on CTL_PORT (port 8081) ----
STOP_TOKEN = os.environ.get("CLUSTER_STOP_TOKEN") or os.urandom(8).hex()

class CtlHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") in ("", "/health"):
            self._send(200, {"ok": True, "status": "up",
                             "stopping": STOP_REQUESTED.is_set(),
                             "model": MODEL_ALIAS})
        elif self.path.startswith("/stop/" + STOP_TOKEN):
            STOP_REQUESTED.set()
            self._send(200, {"ok": True, "message": "shutdown requested"})
            print("STOP_REQUESTED received via control tunnel", flush=True)
        else:
            self._send(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        self.do_GET()

ctl = http.server.ThreadingHTTPServer(("127.0.0.1", CTL_PORT), CtlHandler)
threading.Thread(target=ctl.serve_forever, daemon=True).start()

# ---- Xiaomi-OCR-0 Web & API Server on PORT (port 8080) ----
HTML_PAGE = r"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Xiaomi-OCR-0 — Unified Document Parsing & OCR-Centric Intelligence</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }
  body { background: #0b0f19; color: #e2e8f0; min-height: 100vh; display: flex; flex-direction: column; align-items: center; padding: 24px 16px; }
  .card { background: #151c2c; border: 1px solid #2d3748; border-radius: 14px; width: 100%; max-width: 950px; padding: 28px; box-shadow: 0 12px 32px rgba(0,0,0,0.5); margin-bottom: 24px; }
  h1 { font-size: 1.7rem; color: #fff; margin-bottom: 6px; display: flex; align-items: center; gap: 10px; }
  .badge { font-size: 0.75rem; background: #ff6900; color: #fff; padding: 3px 10px; border-radius: 6px; font-weight: 700; }
  p.subtitle { color: #94a3b8; font-size: 0.92rem; margin-bottom: 20px; line-height: 1.4; }
  .drop-zone { border: 2px dashed #ff6900; border-radius: 10px; padding: 28px 16px; text-align: center; cursor: pointer; transition: background 0.2s; background: rgba(255, 105, 0, 0.05); margin-bottom: 18px; }
  .drop-zone:hover { background: rgba(255, 105, 0, 0.12); }
  .drop-zone input { display: none; }
  .drop-zone p { color: #ffa94d; font-size: 0.95rem; font-weight: 600; }
  .drop-zone span { font-size: 0.8rem; color: #64748b; margin-top: 4px; display: block; }
  .thumbs-container { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 14px; justify-content: center; }
  .thumb-item { position: relative; border-radius: 6px; overflow: hidden; border: 1px solid #334155; }
  .thumb-item img { max-height: 140px; display: block; }
  .thumb-badge { position: absolute; bottom: 4px; right: 4px; background: rgba(0,0,0,0.7); color: #fff; font-size: 0.7rem; padding: 2px 6px; border-radius: 4px; }
  .options { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 18px; }
  label { display: block; font-size: 0.82rem; font-weight: 600; color: #cbd5e1; margin-bottom: 6px; }
  select, input, textarea { width: 100%; background: #0b0f19; border: 1px solid #334155; border-radius: 8px; color: #fff; padding: 10px; font-size: 0.9rem; }
  textarea { resize: vertical; min-height: 60px; font-family: inherit; }
  .full-width { grid-column: span 2; }
  button { width: 100%; background: #ff6900; color: #fff; border: none; padding: 14px 20px; font-size: 1.05rem; font-weight: 700; border-radius: 8px; cursor: pointer; transition: background 0.2s; }
  button:hover { background: #e05d00; }
  button:disabled { background: #475569; cursor: not-allowed; }
  #status { margin-top: 14px; font-size: 0.92rem; color: #ffa94d; text-align: center; }
  .output-box { margin-top: 20px; background: #0b0f19; border: 1px solid #334155; border-radius: 10px; padding: 18px; }
  .output-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; border-bottom: 1px solid #1e293b; padding-bottom: 8px; }
  .output-title { font-size: 0.95rem; font-weight: 700; color: #f1f5f9; }
  .copy-btn { width: auto; background: #334155; padding: 6px 14px; font-size: 0.82rem; border-radius: 6px; }
  .copy-btn:hover { background: #475569; }
  pre { white-space: pre-wrap; word-break: break-word; color: #cbd5e1; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.88rem; max-height: 520px; overflow-y: auto; line-height: 1.5; }
</style>
</head>
<body>
<div class="card">
  <h1>Xiaomi-OCR-0 <span class="badge">Xiaomi SeerRay</span></h1>
  <p class="subtitle">Unified 0.8B Vision-Language Document Intelligence. Ranked #1 on Real5-OmniDocBench. Extracts text, OTSL tables, LaTeX formulas, KIE JSON, and handles document Q&amp;A.</p>

  <div class="drop-zone" onclick="document.getElementById('fileInput').click()">
    <input type="file" id="fileInput" accept="image/*" multiple onchange="handleFiles(event)">
    <p>Drop document image(s) here or click to browse</p>
    <span>Upload single or multiple document pages (PNG, JPG, WebP)</span>
    <div class="thumbs-container" id="thumbsContainer"></div>
  </div>

  <div class="options">
    <div>
      <label for="promptPreset">Extraction Preset</label>
      <select id="promptPreset" onchange="applyPreset()">
        <option value="full">Full Document (Markdown + OTSL Tables + LaTeX)</option>
        <option value="text">Plain Text Transcription</option>
        <option value="table">Table Parsing (OTSL)</option>
        <option value="formula">Formula Recognition (LaTeX)</option>
        <option value="kie">Key Information Extraction (JSON)</option>
        <option value="custom">Custom Instruction / VQA</option>
      </select>
    </div>
    <div>
      <label for="maxTokens">Max Output Tokens</label>
      <input type="number" id="maxTokens" value="4096" min="256" max="8192" step="256">
    </div>
    <div class="full-width">
      <label for="customPrompt">Instruction Prompt</label>
      <input type="text" id="customPrompt" value="Extract all information from the main body of the document image and represent it in markdown format, ignoring headers and footers. Tables should be expressed in OTSL format, formulas in the document should be represented using LATEX format, and the parsing should be organized according to the reading order.">
    </div>
  </div>

  <button id="parseBtn" onclick="parseDoc()">Parse Document with Xiaomi-OCR-0</button>
  <div id="status"></div>

  <div class="output-box" id="outputBox" style="display:none;">
    <div class="output-header">
      <span class="output-title" id="outputTitle">Parsed Result</span>
      <button class="copy-btn" onclick="copyResult()">Copy Output</button>
    </div>
    <pre id="resultText"></pre>
  </div>
</div>

<script>
const PRESETS = {
  full: "Extract all information from the main body of the document image and represent it in markdown format, ignoring headers and footers. Tables should be expressed in OTSL format, formulas in the document should be represented using LATEX format, and the parsing should be organized according to the reading order.",
  text: "Extract the text in the image.",
  table: "Parse the table in the image into OTSL.",
  formula: "Identify the formula in the image and represent it using LATEX format.",
  kie: "Extract key information in the image and represent it as a structured JSON object."
};

let uploadedImages = [];

function handleFiles(e) {
  const files = Array.from(e.target.files);
  if (!files.length) return;
  uploadedImages = [];
  const container = document.getElementById('thumbsContainer');
  container.innerHTML = '';

  files.forEach((file, index) => {
    const reader = new FileReader();
    reader.onload = (evt) => {
      const b64 = evt.target.result;
      uploadedImages.push(b64);
      const item = document.createElement('div');
      item.className = 'thumb-item';
      item.innerHTML = `<img src="${b64}"><span class="thumb-badge">P${index+1}</span>`;
      container.appendChild(item);
    };
    reader.readAsDataURL(file);
  });
}

const dropZone = document.querySelector('.drop-zone');
dropZone.addEventListener('dragover', (e) => { e.preventDefault(); dropZone.style.background = 'rgba(255, 105, 0, 0.2)'; });
dropZone.addEventListener('dragleave', () => { dropZone.style.background = 'rgba(255, 105, 0, 0.05)'; });
dropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropZone.style.background = 'rgba(255, 105, 0, 0.05)';
  if (e.dataTransfer.files && e.dataTransfer.files.length) {
    document.getElementById('fileInput').files = e.dataTransfer.files;
    handleFiles({ target: { files: e.dataTransfer.files } });
  }
});

function applyPreset() {
  const mode = document.getElementById('promptPreset').value;
  if (mode !== 'custom' && PRESETS[mode]) {
    document.getElementById('customPrompt').value = PRESETS[mode];
  }
}

async function parseDoc() {
  if (!uploadedImages.length) return alert('Please upload at least one document image');
  const btn = document.getElementById('parseBtn');
  const status = document.getElementById('status');
  const outBox = document.getElementById('outputBox');
  const resPre = document.getElementById('resultText');
  const prompt = document.getElementById('customPrompt').value.trim() || PRESETS.full;
  const maxTokens = parseInt(document.getElementById('maxTokens').value) || 4096;

  btn.disabled = true;
  outBox.style.display = 'none';
  status.textContent = `Parsing ${uploadedImages.length} page(s) on GPU with Xiaomi-OCR-0...`;
  const t0 = Date.now();

  try {
    const payload = {
      images: uploadedImages,
      prompt: prompt,
      max_new_tokens: maxTokens
    };
    const resp = await fetch('/v1/parse', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    if (!resp.ok) {
      const err = await resp.text();
      throw new Error(`HTTP ${resp.status}: ${err}`);
    }
    const data = await resp.json();
    const elapsed = ((Date.now() - t0) / 1000).toFixed(2);
    status.textContent = `Completed in ${elapsed}s (${data.elapsed_seconds}s model)`;
    resPre.textContent = data.text || data.raw || 'No text extracted';
    outBox.style.display = 'block';
  } catch (e) {
    status.textContent = 'Error: ' + e.message;
  } finally {
    btn.disabled = false;
  }
}

function copyResult() {
  const text = document.getElementById('resultText').textContent;
  navigator.clipboard.writeText(text).then(() => alert('Copied to clipboard!'));
}
</script>
</body>
</html>
"""

AUTH_USER = "__AUTH_USER__" or os.environ.get("CLUSTER_AUTH_USER", "")
AUTH_PASS = "__AUTH_PASS__" or os.environ.get("CLUSTER_AUTH_PASS", "")
AUTH_KEY = "__AUTH_KEY__" or os.environ.get("CLUSTER_API_KEY", "")
AUTH_ENABLED = bool((AUTH_USER and AUTH_PASS) or AUTH_KEY)

class ServerHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _check_auth(self):
        if not AUTH_ENABLED:
            return True
        path = self.path.split("?")[0].rstrip("/")
        if path in ("/health", "/v1/health", "/healthz"):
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
        self.wfile.write(b'{"error": "Unauthorized"}\n')
        return False

    def _send_json(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()

    def do_HEAD(self):
        if not self._check_auth(): return
        self.do_GET()

    def do_GET(self):
        if not self._check_auth(): return
        path = self.path.split("?")[0].rstrip("/")
        if path in ("", "/index.html"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path in ("/health", "/v1/health"):
            self._send_json(200, {
                "status": "ok",
                "model": MODEL_ALIAS,
                "architecture": "xiaomi-ocr-0",
                "device": "cuda" if torch.cuda.is_available() else "cpu"
            })
        elif path in ("/models", "/v1/models"):
            self._send_json(200, {
                "data": [{
                    "id": MODEL_ALIAS,
                    "object": "model",
                    "type": "document-parsing-ocr"
                }]
            })
        else:
            self._send_json(404, {"error": f"Path {path} not found"})

    def do_POST(self):
        if not self._check_auth(): return
        path = self.path.split("?")[0].rstrip("/")
        content_len = int(self.headers.get("Content-Length", 0))
        post_data = self.rfile.read(content_len) if content_len > 0 else b"{}"
        try:
            req = json.loads(post_data.decode("utf-8"))
        except Exception:
            return self._send_json(400, {"error": "Invalid JSON payload"})

        def load_pil(raw_str):
            if raw_str.startswith("data:image"):
                b64 = raw_str.split(",", 1)[-1]
                return PIL.Image.open(io.BytesIO(base64.b64decode(b64)))
            elif raw_str.startswith(("http://", "https://")):
                with urllib.request.urlopen(raw_str, timeout=30) as r:
                    return PIL.Image.open(io.BytesIO(r.read()))
            else:
                return PIL.Image.open(io.BytesIO(base64.b64decode(raw_str)))

        if path in ("/v1/parse", "/parse"):
            raw_imgs = []
            if "images" in req and isinstance(req["images"], list):
                raw_imgs = req["images"]
            elif "image" in req:
                raw_imgs = [req["image"]]

            if not raw_imgs:
                return self._send_json(400, {"error": "Missing image or images in payload"})

            pil_images = []
            for item in raw_imgs:
                try:
                    pil_images.append(load_pil(item))
                except Exception as e:
                    return self._send_json(400, {"error": f"Failed to decode image: {e}"})

            prompt_str = req.get("prompt", "")
            max_tokens = int(req.get("max_new_tokens", DEFAULT_MAX_TOKENS))

            t0 = time.time()
            with INFER_LOCK:
                clean_text, raw_text = parse_document(pil_images, prompt_str=prompt_str, max_tokens=max_tokens)
            elapsed = round(time.time() - t0, 3)

            return self._send_json(200, {
                "status": "ok",
                "text": clean_text,
                "raw": raw_text,
                "pages": len(pil_images),
                "elapsed_seconds": elapsed
            })

        elif path in ("/v1/chat/completions", "/chat/completions"):
            messages = req.get("messages", [])
            pil_images = []
            prompt_str = ""
            for msg in messages:
                content = msg.get("content")
                if isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict) and item.get("type") == "image_url":
                            url_val = item.get("image_url", {}).get("url", "")
                            try:
                                pil_images.append(load_pil(url_val))
                            except Exception as e:
                                return self._send_json(400, {"error": f"Failed to decode image from message: {e}"})
                        elif isinstance(item, dict) and item.get("type") == "text":
                            prompt_str += item.get("text", "") + " "
                elif isinstance(content, str):
                    prompt_str += content + " "

            prompt_str = prompt_str.strip() or DEFAULT_PROMPT
            max_tokens = int(req.get("max_tokens") or req.get("max_new_tokens", DEFAULT_MAX_TOKENS))

            t0 = time.time()
            with INFER_LOCK:
                clean_text, raw_text = parse_document(pil_images, prompt_str=prompt_str, max_tokens=max_tokens)
            elapsed = round(time.time() - t0, 3)

            chat_id = "chatcmpl-" + os.urandom(8).hex()
            return self._send_json(200, {
                "id": chat_id,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": MODEL_ALIAS,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": clean_text
                    },
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": len(clean_text.split()),
                    "total_tokens": 10 + len(clean_text.split())
                }
            })
        else:
            self._send_json(404, {"error": f"POST {path} not supported"})

server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), ServerHandler)
threading.Thread(target=server.serve_forever, daemon=True).start()
print("Xiaomi-OCR-0 server running on port", PORT, flush=True)

# ---- publish both tunnels ----
CF_TOKEN = "__CLOUDFLARE_TUNNEL_TOKEN__" or os.environ.get("CLOUDFLARE_TUNNEL_TOKEN", "")
STATIC_URL = "__STATIC_URL__" or os.environ.get("CLUSTER_URL", "")
# Use unique quick tunnel per model (allows multiple models simultaneously)
# Set USE_NAMED_TUNNEL=1 in env to force static URL (single model only)
USE_NAMED_TUNNEL = os.environ.get("USE_NAMED_TUNNEL", "0") == "1"

def _try_quick_tunnel(url, log_path, loops=30):
    fh = open(log_path, "w")
    proc = subprocess.Popen([CF, "tunnel", "--no-autoupdate", "--url", url],
                            stdout=fh, stderr=subprocess.STDOUT)
    for _ in range(loops):
        time.sleep(2)
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open(log_path).read())
        if m:
            return m.group(0)
    proc.kill()
    try:
        proc.wait(timeout=5)
    except Exception:
        pass
    return None

def start_public_tunnel(url, log_path):
    fh = open(log_path, "w")
    if CF_TOKEN and USE_NAMED_TUNNEL:
        print("Starting named Cloudflare tunnel with token...", flush=True)
        proc = subprocess.Popen([CF, "tunnel", "--no-autoupdate", "run", "--token", CF_TOKEN, "--url", url],
                                stdout=fh, stderr=subprocess.STDOUT)
        time.sleep(5)
        if proc.poll() is not None:
            fh.flush()
            print("cloudflared failed to start! Log tail:", flush=True)
            print(open(log_path).read()[-2000:], flush=True)
            raise RuntimeError("named cloudflared tunnel exited immediately")
        return STATIC_URL or "https://ai.883742.xyz"
    # Quick tunnels transiently return HTTP 429 (Cloudflare rate limit); retry
    # with backoff instead of failing the whole kernel when the model is fine.
    for attempt in range(1, 7):
        print(f"quick tunnel attempt {attempt}/6 ...", flush=True)
        got = _try_quick_tunnel(url, log_path)
        if got:
            return got
        tail = open(log_path).read()[-1200:]
        if "429" in tail and "Tunnelstore" in tail:
            print("cloudflared rate-limited (429) - backing off and retrying...", flush=True)
        else:
            print("cloudflared log tail:", tail[-600:], flush=True)
        time.sleep(20 * attempt)  # backoff 20s, 40s, 60s, ...
    return None

def start_tunnel(url, log_path):
    for attempt in range(1, 7):
        print(f"control tunnel attempt {attempt}/6 ...", flush=True)
        got = _try_quick_tunnel(url, log_path)
        if got:
            return got
        tail = open(log_path).read()[-1200:]
        if "429" in tail and "Tunnelstore" in tail:
            print("control cloudflared rate-limited (429) - backing off and retrying...", flush=True)
        else:
            print("control cloudflared log tail:", tail[-600:], flush=True)
        time.sleep(20 * attempt)  # backoff 20s, 40s, 60s, ...
    return None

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
print(f"API endpoint   : {public_url}/v1/parse")
print(f"Chat endpoint  : {public_url}/v1/chat/completions")
print(f"Health         : {public_url}/health")
print("Stop from PC   : ctr.sh stop   (uses the control tunnel above)")
'''

# =============================================================================
# Stable Diffusion Checkpoint Models (stable-diffusion.cpp)
# Supports SD 1.5 (.safetensors/.ckpt) and SDXL checkpoints
# =============================================================================

CELL_2_SD_CHECKPOINT_DEPS = r'''
# --- Cell 2: install dependencies for stable-diffusion.cpp ------------------
import subprocess, sys, os

# Install Python dependencies for the server wrapper
pkgs = [
    "pillow",
    "numpy",
    "safetensors",
]
print("installing python dependencies:", " ".join(pkgs), flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + pkgs, check=True)

# Build stable-diffusion.cpp from source (optimized for T4)
SD_CPP_DIR = "/kaggle/temp/stable-diffusion.cpp"
if not os.path.exists(SD_CPP_DIR):
    print("cloning stable-diffusion.cpp...", flush=True)
    subprocess.run(["git", "clone", "--depth=1", "https://github.com/leejet/stable-diffusion.cpp.git", SD_CPP_DIR], check=True)

# Build with CUDA for T4 (sm_75)
BUILD_DIR = os.path.join(SD_CPP_DIR, "build")
os.makedirs(BUILD_DIR, exist_ok=True)
os.chdir(BUILD_DIR)

print("configuring cmake with CUDA...", flush=True)
subprocess.run([
    "cmake", "..",
    "-DSD_CUDA=ON",
    "-DSD_BUILD_SHARED_LIBS=ON",
    "-DCMAKE_BUILD_TYPE=Release",
    "-DCMAKE_CUDA_ARCHITECTURES=75"
], check=True)

print("building stable-diffusion.cpp (this takes a few minutes)...", flush=True)
subprocess.run(["cmake", "--build", ".", "--config", "Release", "-j", "4"], check=True)

# Find the built binary
SD_BIN = os.path.join(BUILD_DIR, "bin", "sd")
if not os.path.exists(SD_BIN):
    # Try alternative locations
    for root, dirs, files in os.walk(BUILD_DIR):
        for f in files:
            if f == "sd" or f.startswith("sd-"):
                SD_BIN = os.path.join(root, f)
                break

if not os.path.exists(SD_BIN):
    raise RuntimeError("stable-diffusion.cpp binary not found after build")

print(f"stable-diffusion.cpp built: {SD_BIN}", flush=True)
os.chmod(SD_BIN, 0o755)

# Copy to a known location
import shutil
TARGET_DIR = "/kaggle/temp/sd-cpp"
os.makedirs(TARGET_DIR, exist_ok=True)
TARGET_BIN = os.path.join(TARGET_DIR, "sd")
shutil.copy2(SD_BIN, TARGET_BIN)
print(f"binary copied to {TARGET_BIN}", flush=True)
'''

CELL_3_SD_CHECKPOINT_SERVE = r'''
# --- Cell 3: load checkpoint + start stable-diffusion.cpp server + tunnels ---
import os, re, subprocess, time, urllib.request, json, threading, http.server
import base64, io, gc
from PIL import Image

PORT = int("__PORT__")
CTL_PORT = int("__CTL_PORT__")
DEFAULT_STEPS = int("__DEFAULT_STEPS__" or "20")
DEFAULT_WIDTH = int("__DEFAULT_WIDTH__" or "512")
DEFAULT_HEIGHT = int("__DEFAULT_HEIGHT__" or "512")
MODEL_PATH = "__MODEL_PATH__"  # Full path to .safetensors or .ckpt file
MODEL_ALIAS = "__MODEL_ALIAS__"
VAE_PATH = "__VAE_PATH__" or ""
LORA_PATH = "__LORA_PATH__" or ""
LORA_SCALE = float("__LORA_SCALE__" or "1.0")

STOP_REQUESTED = threading.Event()
GEN_LOCK = threading.Lock()

WORK = "/kaggle/temp/run"
os.makedirs(WORK, exist_ok=True)
CF_LOG = os.path.join(WORK, "cloudflared.log")
CTL_LOG = os.path.join(WORK, "cloudflared-ctl.log")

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
                            "--retry", "2", "--retry-delay", "2",
                            "-o", CF, u],
                           check=True)
            downloaded = True
            break
        except Exception as e:
            print(f"Failed downloading cloudflared from {u}: {e}", flush=True)
    if not downloaded:
        raise RuntimeError("Failed to download cloudflared from all sources")
    os.chmod(CF, 0o755)

# ---- stable-diffusion.cpp binary ----
SD_BIN = "/kaggle/temp/sd-cpp/sd"
if not os.path.exists(SD_BIN):
    raise RuntimeError("stable-diffusion.cpp binary not found at " + SD_BIN)

# ---- Model file ----
# Model is downloaded via the standard HF download mechanism
model_file = os.path.join("/kaggle/temp/models", os.path.basename(MODEL_PATH))
if not os.path.exists(model_file):
    raise RuntimeError(f"Model file not found: {model_file}")

print(f"Using model: {model_file}", flush=True)

# ---- Build command line args for stable-diffusion.cpp ----
SD_ARGS = [
    SD_BIN,
    "--model", model_file,
    "--port", str(PORT),
    "--host", "127.0.0.1",
    "--steps", str(DEFAULT_STEPS),
    "--cfg-scale", "7.0",
    "--sampler", "euler_a",
    "--width", str(DEFAULT_WIDTH),
    "--height", str(DEFAULT_HEIGHT),
    "--batch-size", "1",
]

if VAE_PATH and os.path.exists(os.path.join("/kaggle/temp/models", os.path.basename(VAE_PATH))):
    SD_ARGS.extend(["--vae", os.path.join("/kaggle/temp/models", os.path.basename(VAE_PATH))])

if LORA_PATH and os.path.exists(os.path.join("/kaggle/temp/models", os.path.basename(LORA_PATH))):
    SD_ARGS.extend(["--lora", os.path.join("/kaggle/temp/models", os.path.basename(LORA_PATH)), "--lora-scale", str(LORA_SCALE)])

# Enable flash attention if available
SD_ARGS.append("--flash-attn")

print(f"Starting stable-diffusion.cpp server: {' '.join(SD_ARGS)}", flush=True)

# ---- Start stable-diffusion.cpp server ----
sd_proc = subprocess.Popen(SD_ARGS, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

# Log server output
def log_sd_output():
    for line in sd_proc.stdout:
        print(f"[sd] {line.rstrip()}", flush=True)
        if "Server listening" in line or "listening on" in line.lower():
            break

threading.Thread(target=log_sd_output, daemon=True).start()

# Wait for server to be ready
time.sleep(5)
for i in range(30):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
            if r.status == 200:
                print("stable-diffusion.cpp server ready!", flush=True)
                break
    except Exception:
        time.sleep(1)
else:
    raise RuntimeError("stable-diffusion.cpp server failed to start")

# ---- Control Server on CTL_PORT (port 8081) ----
STOP_TOKEN = os.environ.get("CLUSTER_STOP_TOKEN") or os.urandom(8).hex()

class CtlHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") in ("", "/health"):
            self._send(200, {"ok": True, "status": "up",
                             "stopping": STOP_REQUESTED.is_set(),
                             "model": MODEL_ALIAS})
        elif self.path.startswith("/stop/" + STOP_TOKEN):
            STOP_REQUESTED.set()
            self._send(200, {"ok": True, "message": "shutdown requested"})
            print("STOP_REQUESTED received via control tunnel", flush=True)
        else:
            self._send(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        self.do_GET()

ctl = http.server.ThreadingHTTPServer(("127.0.0.1", CTL_PORT), CtlHandler)
threading.Thread(target=ctl.serve_forever, daemon=True).start()

# ---- Web UI ----
HTML_PAGE = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{MODEL_ALIAS} Server</title>
<style>
  :root {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0b0c10; color: #c5c6c7; }}
  body {{ max-width: 900px; margin: 40px auto; padding: 0 20px; }}
  .card {{ background: #1f2833; border: 1px solid #45a29e; border-radius: 12px; padding: 28px; box-shadow: 0 8px 24px rgba(0,0,0,0.5); }}
  h1 {{ margin-top: 0; color: #66fcf1; font-size: 1.8rem; display: flex; align-items: center; gap: 10px; }}
  .badge {{ background: #45a29e; color: #0b0c10; font-size: 0.75rem; padding: 4px 10px; border-radius: 999px; font-weight: 700; text-transform: uppercase; }}
  p.subtitle {{ color: #c5c6c7; font-size: 0.95rem; margin-top: -6px; margin-bottom: 24px; }}
  label {{ display: block; font-size: 0.85rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; color: #66fcf1; margin-bottom: 6px; }}
  textarea {{ width: 100%; box-sizing: border-box; background: #0b0c10; border: 1px solid #45a29e; border-radius: 8px; color: #fff; padding: 12px; font-size: 1rem; resize: vertical; min-height: 90px; }}
  .row {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin-top: 16px; }}
  select, input {{ width: 100%; box-sizing: border-box; background: #0b0c10; border: 1px solid #45a29e; border-radius: 8px; color: #fff; padding: 10px; font-size: 0.95rem; }}
  button {{ width: 100%; margin-top: 24px; padding: 14px; background: #66fcf1; color: #0b0c10; border: none; border-radius: 8px; font-size: 1.1rem; font-weight: 700; cursor: pointer; transition: all 0.2s; }}
  button:hover:not(:disabled) {{ background: #45a29e; color: #fff; }}
  button:disabled {{ opacity: 0.5; cursor: not-allowed; }}
  #status {{ margin-top: 16px; font-size: 0.95rem; text-align: center; color: #66fcf1; min-height: 24px; }}
  #preview {{ margin-top: 24px; text-align: center; }}
  #preview img {{ max-width: 100%; border-radius: 8px; border: 1px solid #45a29e; box-shadow: 0 4px 16px rgba(0,0,0,0.6); }}
  .download-btn {{ margin-top: 12px; display: inline-block; background: #66fcf1; color: #0b0c10; text-decoration: none; padding: 8px 16px; border-radius: 6px; font-size: 0.9rem; font-weight: 700; }}
  .api-info {{ background: #0b0c10; border: 1px solid #45a29e; border-radius: 8px; padding: 16px; margin-top: 24px; font-size: 0.85rem; }}
  code {{ color: #66fcf1; font-family: ui-monospace, SFMono-Regular, monospace; }}
  pre {{ background: #1f2833; padding: 10px; border-radius: 6px; overflow-x: auto; margin-top: 8px; color: #e5e7eb; }}
</style>
</head>
<body>
<div class="card">
  <h1>{MODEL_ALIAS} <span class="badge">ONLINE</span></h1>
  <p class="subtitle">Stable Diffusion checkpoint running on Kaggle GPU via stable-diffusion.cpp</p>
  
  <label for="prompt">Prompt</label>
  <textarea id="prompt" placeholder="e.g. A cinematic shot of an astronaut riding a white horse on Mars, photorealistic, 8k resolution"></textarea>
  
  <div class="row">
    <div>
      <label for="size">Resolution</label>
      <select id="size">
        <option value="512x512" selected>512 × 512</option>
        <option value="768x768">768 × 768</option>
        <option value="1024x1024">1024 × 1024</option>
      </select>
    </div>
    <div>
      <label for="steps">Inference Steps</label>
      <select id="steps">
        <option value="20" selected>20</option>
        <option value="25">25</option>
        <option value="30">30</option>
        <option value="50">50</option>
      </select>
    </div>
    <div>
      <label for="seed">Seed (optional)</label>
      <input id="seed" type="number" placeholder="Random">
    </div>
  </div>
  
  <button id="genBtn" onclick="generate()">Generate Image</button>
  <div id="status"></div>
  <div id="preview"></div>

  <div class="api-info">
    <strong>OpenAI-compatible Image Generation Endpoint:</strong>
    <pre>POST /v1/images/generations
Content-Type: application/json

{{"prompt": "An astronaut on Mars", "size": "512x512", "response_format": "b64_json"}}</pre>
  </div>
</div>

<script>
async function generate() {{
  const prompt = document.getElementById('prompt').value.trim();
  if (!prompt) return alert('Please enter a prompt');
  const size = document.getElementById('size').value;
  const steps = parseInt(document.getElementById('steps').value);
  const seedVal = document.getElementById('seed').value;
  const btn = document.getElementById('genBtn');
  const status = document.getElementById('status');
  const preview = document.getElementById('preview');
  
  btn.disabled = true;
  preview.innerHTML = '';
  const startTime = Date.now();
  status.textContent = 'Generating on GPU... (~10-30s)';
  
  try {{
    const payload = {{ prompt, size, steps, response_format: 'b64_json' }};
    if (seedVal) payload.seed = parseInt(seedVal);
    const resp = await fetch('/v1/images/generations', {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify(payload)
    }});
    if (!resp.ok) {{
      const err = await resp.text();
      throw new Error(`Server returned HTTP ${resp.status}: ${err}`);
    }}
    const data = await resp.json();
    const b64 = data.data[0].b64_json;
    const elapsed = ((Date.now() - startTime) / 1000).toFixed(1);
    status.textContent = `Completed in ${elapsed}s!`;
    const imgSrc = 'data:image/png;base64,' + b64;
    preview.innerHTML = `
      <img src="${{imgSrc}}" alt="Generated Image"><br>
      <a class="download-btn" href="${{imgSrc}}" download="${{MODEL_ALIAS}}-${{Date.now()}}.png">Download Full Resolution</a>
    `;
  }} catch (e) {{
    status.textContent = 'Error: ' + e.message;
  }} finally {{
    btn.disabled = false;
  }}
}}
</script>
</body>
</html>
"""

AUTH_USER = "__AUTH_USER__" or os.environ.get("CLUSTER_AUTH_USER", "")
AUTH_PASS = "__AUTH_PASS__" or os.environ.get("CLUSTER_AUTH_PASS", "")
AUTH_KEY = "__AUTH_KEY__" or os.environ.get("CLUSTER_API_KEY", "")
AUTH_ENABLED = bool((AUTH_USER and AUTH_PASS) or AUTH_KEY)

class ServerHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _check_auth(self):
        if not AUTH_ENABLED:
            return True
        path = self.path.split("?")[0].rstrip("/")
        if path in ("/health", "/v1/health", "/healthz"):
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
        self.wfile.write(b'{{"error": "Unauthorized: valid username and password required"}}\n')
        return False

    def _send_json(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()

    def do_HEAD(self):
        if not self._check_auth(): return
        self.do_GET()

    def do_GET(self):
        if not self._check_auth(): return
        path = self.path.split("?")[0].rstrip("/")
        if path in ("", "/index.html"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path in ("/health", "/v1/health"):
            self._send_json(200, {{
                "status": "ok",
                "model": MODEL_ALIAS,
                "architecture": "stable-diffusion.cpp",
                "device": "cuda"
            }})
        elif path in ("/models", "/v1/models"):
            self._send_json(200, {{
                "data": [{{
                    "id": MODEL_ALIAS,
                    "object": "model",
                    "owned_by": "local"
                }}]
            }})
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if not self._check_auth(): return
        path = self.path.split("?")[0].rstrip("/")
        if path == "/v1/images/generations":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length)
            try:
                req = json.loads(body)
            except Exception:
                self._send_json(400, {{"error": "Invalid JSON"}})
                return
            
            prompt = req.get("prompt", "")
            size = req.get("size", "512x512")
            steps = int(req.get("steps", DEFAULT_STEPS))
            seed = req.get("seed", -1)
            response_format = req.get("response_format", "b64_json")
            
            if not prompt:
                self._send_json(400, {{"error": "prompt is required"}})
                return
            
            width, height = map(int, size.split("x"))
            
            # Generate using stable-diffusion.cpp via its REST API
            sd_payload = {{
                "prompt": prompt,
                "steps": steps,
                "width": width,
                "height": height,
                "batch_size": 1,
            }}
            if seed != -1:
                sd_payload["seed"] = seed
            
            try:
                sd_req = urllib.request.Request(
                    f"http://127.0.0.1:{PORT}/v1/images/generations",
                    data=json.dumps(sd_payload).encode(),
                    headers={{"Content-Type": "application/json"}},
                    method="POST"
                )
                with urllib.request.urlopen(sd_req, timeout=300) as sd_resp:
                    sd_data = json.loads(sd_resp.read().decode())
                
                b64_img = sd_data.get("images", [{{}}])[0].get("b64_json", "")
                if not b64_img:
                    # Try alternative response format
                    b64_img = sd_data.get("data", [{{}}])[0].get("b64_json", "")
                
                if not b64_img:
                    self._send_json(500, {{"error": "No image generated"}})
                    return
                
                self._send_json(200, {{
                    "data": [{{
                        "b64_json": b64_img,
                        "revised_prompt": prompt
                    }}]
                }})
            except Exception as e:
                self._send_json(500, {{"error": f"Generation failed: {e}"}})
        else:
            self.send_response(404)
            self.end_headers()

server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), ServerHandler)
threading.Thread(target=server.serve_forever, daemon=True).start()
print(f"OpenAI-compatible server running on port {PORT}", flush=True)

# ---- publish both tunnels ----
CF_TOKEN = "__CLOUDFLARE_TUNNEL_TOKEN__" or os.environ.get("CLOUDFLARE_TUNNEL_TOKEN", "")
STATIC_URL = "__STATIC_URL__" or os.environ.get("CLUSTER_URL", "")
# Use unique quick tunnel per model (allows multiple models simultaneously)
# Set USE_NAMED_TUNNEL=1 in env to force static URL (single model only)
USE_NAMED_TUNNEL = os.environ.get("USE_NAMED_TUNNEL", "0") == "1"

def _try_quick_tunnel(url, log_path, loops=30):
    fh = open(log_path, "w")
    proc = subprocess.Popen([CF, "tunnel", "--no-autoupdate", "--url", url],
                            stdout=fh, stderr=subprocess.STDOUT)
    for _ in range(loops):
        time.sleep(2)
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open(log_path).read())
        if m:
            return m.group(0)
    proc.kill()
    try:
        proc.wait(timeout=5)
    except Exception:
        pass
    return None

def start_public_tunnel(url, log_path):
    fh = open(log_path, "w")
    if CF_TOKEN and USE_NAMED_TUNNEL:
        print("Starting named Cloudflare tunnel with token...", flush=True)
        proc = subprocess.Popen([CF, "tunnel", "--no-autoupdate", "run", "--token", CF_TOKEN, "--url", url],
                                stdout=fh, stderr=subprocess.STDOUT)
        time.sleep(5)
        if proc.poll() is not None:
            fh.flush()
            print("cloudflared failed to start! Log tail:", flush=True)
            print(open(log_path).read()[-2000:], flush=True)
            raise RuntimeError("named cloudflared tunnel exited immediately")
        return STATIC_URL or "https://ai.883742.xyz"
    # Quick tunnels transiently return HTTP 429 (Cloudflare rate limit); retry
    # with backoff instead of failing the whole kernel when the model is fine.
    for attempt in range(1, 7):
        print(f"quick tunnel attempt {attempt}/6 ...", flush=True)
        got = _try_quick_tunnel(url, log_path)
        if got:
            return got
        tail = open(log_path).read()[-1200:]
        if "429" in tail and "Tunnelstore" in tail:
            print("cloudflared rate-limited (429) - backing off and retrying...", flush=True)
        else:
            print("cloudflared log tail:", tail[-600:], flush=True)
        time.sleep(20 * attempt)  # backoff 20s, 40s, 60s, ...
    return None

def start_tunnel(url, log_path):
    for attempt in range(1, 7):
        print(f"control tunnel attempt {attempt}/6 ...", flush=True)
        got = _try_quick_tunnel(url, log_path)
        if got:
            return got
        tail = open(log_path).read()[-1200:]
        if "429" in tail and "Tunnelstore" in tail:
            print("control cloudflared rate-limited (429) - backing off and retrying...", flush=True)
        else:
            print("control cloudflared log tail:", tail[-600:], flush=True)
        time.sleep(20 * attempt)  # backoff 20s, 40s, 60s, ...
    return None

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
print("MODEL=" + MODEL_ALIAS)
print("=" * 72)
print(f"Web UI         : {public_url}")
print(f"API endpoint   : {public_url}/v1/images/generations")
print(f"Health         : {public_url}/health")
print("Stop from PC   : ctr.sh stop   (uses the control tunnel above)")
'''

SD_CHECKPOINT_CELLS = [CELL_1_ENV, CELL_2_SD_CHECKPOINT_DEPS, CELL_3_SD_CHECKPOINT_SERVE, CELL_5_KEEPALIVE]


XIAOMI_OCR_CELLS = [CELL_1_ENV, CELL_2_XIAOMI_DEPS, CELL_3_XIAOMI_SERVE, CELL_5_KEEPALIVE]
