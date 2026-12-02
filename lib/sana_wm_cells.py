"""SANA-WM (bidirectional world model) notebook cells.

Efficient-Large-Model/SANA-WM_bidirectional is an image-to-video world model:
given a first frame, a prompt and a camera trajectory (a WASD/IJKL DSL string
or an (F,4,4) camera-to-world .npy) it rolls out a 704x1280 clip with 6-DoF
camera control.

This is NOT a chat / llama.cpp model. The cells:

1. clone NVlabs/Sana pinned to the SANA-WM initial-release commit
   (40151c81 == PR #379 "Add SANA-WM initial release"), which contains
   ``inference_video_scripts/inference_sana_wm.py`` plus the full pipeline;
2. install the Sana-WM deps (mmcv==1.7.2 with --no-build-isolation,
   flash-attn with a stub for its CUDA extension, pi3 for intrinsic
   estimation, imageio[pyav,ffmpeg] for mp4 writing);
3. download ONLY the Stage-1 artefacts (DiT ~10.65 GB + LTX-2 VAE ~2.44 GB
   + config.yaml). The refiner/ (37.76 GB transformer + 46 GB gemma text
   encoder) and the full 103 GB tree are intentionally skipped: they cannot
   fit two T4s, and the model decodes Stage-1 latents with the Sana VAE when
   ``refiner=None``. gemma-2-2b-it and Pi3X download on first use;
4. build ``SanaWMPipeline(config, model_path, device="cuda", refiner=None,
   offload_vae=True)`` and, when two GPUs are present, move gemma to device 1
   so the 16 GB DiT card keeps headroom;
5. serve a job-based video API (/health, /v1/videos/generations,
   /v1/videos/{id}, /video/{id}.mp4, /last_video) plus a WASD/IJKL web UI,
   and publish the standard two Cloudflare tunnels so ``bin/cluster video``
   and the ``stop`` flow work unchanged.

History: reference the multimodalart/sana-wm Space (vendors the PR branch)
and HF Efficient-Large-Model/SANA-WM_bidirectional (data-only repo; the
inference code lives in NVlabs/Sana).
"""

# Placeholders consumed by these cells (all substituted by the generator):
#   __SANA_REPO__, __SANA_COMMIT__, __SANA_SRC__, __HF_REPO__,
#   __SANA_MODEL_DIR__, __SANA_MODEL_FILE__, __SANA_MODEL_SIZE_GB__,
#   __SANA_VAE_SIZE_GB__, __SANA_INTRINSICS__, __SANA_DEVICE_SPLIT__,
#   __SANA_DEFAULT_FRAMES__, __SANA_DEFAULT_FPS__, __SANA_DEFAULT_STEPS__,
#   __SANA_MIN_DISK_GB__, __SANA_VIDEO_PREFIX__
# plus the shared __PROJECT_NAME__ / __MODEL_ALIAS__ / __PORT__ / __CTL_PORT__ /
# __SERVE_MINUTES__ and the optional cloudflared/auth placeholders.
#
# NOTE: this module never writes the dunders "__name__" / "__main__" /
# "__init__" etc. inside cell source — the generator would treat them as
# unsubstituted placeholders.

CELL_SANA_SETUP = r'''
# --- Cell 2: clone Sana (SANA-WM release commit) + install deps + weights ----
import os, sys, subprocess, time

os.environ.setdefault("DISABLE_XFORMERS", "1")

SANA_REPO   = "__SANA_REPO__"
SANA_COMMIT = "__SANA_COMMIT__"
SANA_SRC    = "__SANA_SRC__"
HF_REPO     = "__HF_REPO__"
MODEL_DIR   = "__SANA_MODEL_DIR__"
MODEL_FILE  = "__SANA_MODEL_FILE__"
MODEL_GB    = float("__SANA_MODEL_SIZE_GB__")
VAE_GB      = float("__SANA_VAE_SIZE_GB__")
MIN_DISK_GB = float("__SANA_MIN_DISK_GB__")

def run(cmd, cwd=None, env=None):
    print("+", " ".join(cmd) if isinstance(cmd, list) else cmd, flush=True)
    return subprocess.run(cmd, cwd=cwd, env=env, check=True)

print("--- GPU ---", flush=True)
print(subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total",
                      "--format=csv"], capture_output=True, text=True).stdout
      or "no nvidia-smi", flush=True)

# ---- disk preflight (DiT + VAE + gemma text encoder + pi3 + the repo) -------
st = os.statvfs("/kaggle/temp")
free_gb = st.f_bavail * st.f_frsize / 1e9
print("temp free: %.1f GB (need >= %.1f GB)" % (free_gb, MIN_DISK_GB), flush=True)
if free_gb < MIN_DISK_GB:
    raise RuntimeError("not enough disk in /kaggle/temp: %.1f GB < %.1f GB"
                       % (free_gb, MIN_DISK_GB))

# ---- 1. clone the Sana repo at the SANA-WM initial-release commit -----------
if not os.path.isdir(os.path.join(SANA_SRC, ".git")):
    os.makedirs("/kaggle/temp", exist_ok=True)
    run(["git", "clone", "--filter=blob:none", "--no-checkout",
         "https://github.com/%s.git" % SANA_REPO, SANA_SRC])
    run(["git", "-C", SANA_SRC, "fetch", "origin", SANA_COMMIT])
    run(["git", "-C", SANA_SRC, "checkout", "FETCH_HEAD"])
    assert os.path.isfile(os.path.join(
        SANA_SRC, "inference_video_scripts", "inference_sana_wm.py")), \
        "inference_sana_wm.py missing after checkout -- wrong commit?"
print("Sana checkout OK:", SANA_COMMIT, flush=True)

# ---- 2. python deps ----------------------------------------------------------
print("installing setuptools<80 + wheel (mmcv needs them at build time) ...",
      flush=True)
run([sys.executable, "-m", "pip", "install", "-q", "setuptools<80", "wheel"])

def pip_install(*pkgs, env=None):
    run([sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation",
         *pkgs], env=env)

try:
    import mmcv  # noqa: F401
    print("mmcv already present", flush=True)
except Exception:
    print("installing mmcv==1.7.2 (no-build-isolation, lite ops) ...", flush=True)
    _env = dict(os.environ)
    _env["MMCV_WITH_OPS"] = "0"     # pure-ops wheel: no CUDA/cpp build -> minutes
    pip_install("mmcv==1.7.2", env=_env)
print("mmcv OK", flush=True)

# flash-attn: skip the CUDA kernel build and stub the missing module so the
# import succeeds (SANA-WM uses Triton GDN paths, never the real kernels).
import types as _types
if "flash_attn_2_cuda" not in sys.modules:
    sys.modules["flash_attn_2_cuda"] = _types.ModuleType("flash_attn_2_cuda")
try:
    import flash_attn  # noqa: F401
    print("flash-attn already present", flush=True)
except Exception:
    print("installing flash-attn (CUDA build skipped) ...", flush=True)
    _env = dict(os.environ)
    _env["FLASH_ATTENTION_SKIP_CUDA_BUILD"] = "TRUE"
    pip_install("flash-attn>=2.7.0", env=_env)

print("installing SANA-WM runtime deps ...", flush=True)
pip_install(
    "huggingface-hub", "accelerate", "diffusers>=0.37.0", "transformers>=4.44",
    "timm==0.6.13", "pyrallis", "omegaconf", "einops", "ftfy",
    "sentencepiece", "protobuf", "safetensors", "termcolor",
    "opencv-python-headless", "peft==0.18.0",
    "patch_conv", "flash-linear-attention>=0.4.2", "liger_kernel",
    "ml_collections", "plyfile", "scipy", "matplotlib", "imageio[pyav,ffmpeg]",
)
try:
    pip_install("pi3 @ git+https://github.com/yyfz/Pi3.git")
    print("pi3 installed", flush=True)
except Exception as _e:
    print("WARNING pi3 not installed (%s); serving will use default intrinsics"
          % _e, flush=True)

# ---- 3. Stage-1 weights only (DiT + VAE; skip refiner/) ---------------------
from huggingface_hub import hf_hub_download, snapshot_download
os.makedirs(MODEL_DIR, exist_ok=True)

t0 = time.time()
cfg_path = hf_hub_download(HF_REPO, "config.yaml", local_dir=MODEL_DIR)
print("config.yaml ->", cfg_path, flush=True)

dit_path = hf_hub_download(HF_REPO, "dit/%s" % MODEL_FILE, local_dir=MODEL_DIR)
gb = os.path.getsize(dit_path) / 1e9
print("DiT -> %s (%.2f GB)" % (dit_path, gb), flush=True)
if gb < MODEL_GB * 0.95:
    raise RuntimeError("DiT download too small (%.2f GB); expected ~%.1f GB"
                       % (gb, MODEL_GB))

print("downloading vae/ (LTX-2 diffusers, ~%.1f GB) ..." % VAE_GB, flush=True)
snapshot_download(HF_REPO, allow_patterns=["vae/*"], local_dir=MODEL_DIR)
print("weights ready in %.1f min" % ((time.time() - t0) / 60), flush=True)

# ---- 4. import smoke test (registers the SANA-WM nets) ----------------------
sys.path.insert(0, SANA_SRC)
import diffusion.model.nets  # noqa: F401   (registers the Sana-WM blocks)
print("diffusion.model.nets import OK", flush=True)
'''

CELL_SANA_SERVE = r'''
# --- Cell 3: build SanaWMPipeline + job-based video API + tunnels -------------
import os, sys, re, time, json, glob, io, base64, math, random, string
import threading, subprocess, http.server, urllib.request

os.environ.setdefault("DISABLE_XFORMERS", "1")

SANA_SRC = "__SANA_SRC__"
MODEL_DIR = "__SANA_MODEL_DIR__"
MODEL_FILE = "__SANA_MODEL_FILE__"
HF_REPO = "__HF_REPO__"
INTRINSICS_MODE = "__SANA_INTRINSICS__"     # pi3x | default
DEVICE_SPLIT = "__SANA_DEVICE_SPLIT__"      # 1 -> put gemma on GPU 2
DEFAULT_FRAMES = int("__SANA_DEFAULT_FRAMES__")
DEFAULT_FPS = int("__SANA_DEFAULT_FPS__")
DEFAULT_STEPS = int("__SANA_DEFAULT_STEPS__")
VIDEO_PREFIX = "__SANA_VIDEO_PREFIX__"

PORT = int("__PORT__")
CTL_PORT = int("__CTL_PORT__")
SERVE_MINUTES = int("__SERVE_MINUTES__")
MODEL_ALIAS = "__MODEL_ALIAS__"

if str(SANA_SRC) not in sys.path:
    sys.path.insert(0, str(SANA_SRC))

WORK = "/kaggle/temp/run"
VIDEO_DIR = os.path.join(WORK, "videos")
os.makedirs(WORK, exist_ok=True)
os.makedirs(VIDEO_DIR, exist_ok=True)
STOP_REQUESTED = threading.Event()
LOG = open(os.path.join(WORK, "sana_wm.log"), "w")

def log(*a):
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    LOG.write(line + "\n")
    LOG.flush()

log("importing Sana-WM components ...")
import numpy as np
import torch
from PIL import Image

import diffusion.model.nets  # noqa: F401   (registers the Sana-WM blocks)
import pyrallis
from inference_video_scripts.inference_sana_wm import (
    GenerationParams,
    InferenceConfig,
    SanaWMPipeline,
    TARGET_HEIGHT,
    TARGET_WIDTH,
    _snap_num_frames,
    action_string_to_c2w,
    estimate_intrinsics_with_pi3x,
    resize_and_center_crop,
    transform_intrinsics_for_crop,
)
from sana.tools import resolve_hf_path

# ---- model load (Stage-1 only; refiner=None, VAE offloaded) -----------------
cfg_path = os.path.join(MODEL_DIR, "config.yaml")
model_path = os.path.join(MODEL_DIR, "dit", MODEL_FILE)
log("config :", cfg_path)
log("model  :", model_path)

PIPELINE_CONFIG = pyrallis.parse(config_class=InferenceConfig,
                                 config_path=cfg_path, args=[])
# Point the VAE at the local vae/ we downloaded (the HF config uses an hf:// URL).
PIPELINE_CONFIG.vae.vae_pretrained = MODEL_DIR

log("building SanaWMPipeline (reactor=None, offload_vae=True) ...")
t0 = time.time()
PIPELINE = SanaWMPipeline(
    config=PIPELINE_CONFIG,
    model_path=model_path,
    device="cuda",
    refiner=None,                 # decode Stage-1 latents with the Sana VAE
    offload_vae=True,
)
log("pipeline ready in %.1fs" % (time.time() - t0))
# offload_vae=True reloads the VAE per call; push it to CPU now so the 16 GB
# DiT card keeps maximum headroom for sampling activations.
try:
    if getattr(PIPELINE, "vae", None) is not None:
        PIPELINE.vae.to("cpu")
    torch.cuda.empty_cache()
except Exception as _e:
    log("post-build vae offload skipped: %s" % _e)

# ---- optional: move the gemma text encoder to GPU 2 (dual 16 GB cards) ------
def _patch_text_encoder_two_gpu(pipe):
    if DEVICE_SPLIT != "1":
        return False
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        return False
    enc = getattr(pipe, "text_encoder", None)
    if enc is None:
        return False
    enc = enc.to("cuda:1")
    pipe.text_encoder = enc
    ml = pipe.config.text_encoder.model_max_length
    chi = "\n".join(pipe.config.text_encoder.chi_prompt or [])

    def _patched(prompt, negative_prompt):
        if chi:
            prompt = chi + prompt
            max_all = len(pipe.tokenizer.encode(chi)) + ml - 2
        else:
            max_all = ml

        def _enc(text, length):
            tok = pipe.tokenizer([text], max_length=length, padding="max_length",
                                 truncation=True, return_tensors="pt")
            out = pipe.text_encoder(tok.input_ids.to("cuda:1"),
                                    tok.attention_mask.to("cuda:1"))[0].to(pipe.device)
            return out, tok.attention_mask

        cond, cm = _enc(prompt, max_all)
        select = [0] + list(range(-ml + 1, 0))
        cond = cond[:, None][:, :, select]
        cm = cm[:, select]
        neg, nm = _enc(negative_prompt, ml)
        return cond, cm, neg[:, None], nm

    pipe._encode_prompts = _patched
    log("gemma text encoder moved to cuda:1")
    return True

_patch_text_encoder_two_gpu(PIPELINE)

# ---- intrinsics helpers ------------------------------------------------------
def _default_intrinsics(np_img, logger=None):
    """Reasonable pinhole when pi3 is unavailable: ~90 deg horizontal FOV."""
    h, w = np_img.shape[:2]
    fx = fy = w / 2.0
    cx, cy = w / 2.0, h / 2.0
    return np.array([fx, fy, cx, cy], dtype=np.float32)

def _compute_intrinsics(pil_image):
    """Return (num-frames-independent) [fx,fy,cx,cy] for the CROPPED image."""
    if INTRINSICS_MODE == "pi3x":
        try:
            arr = np.asarray(pil_image)
            intr = estimate_intrinsics_with_pi3x(pil_image, torch.device("cuda"), log)
            return intr.astype(np.float32)
        except Exception as _e:
            log("pi3 intrinsics failed (%s); using default" % _e)
    return _default_intrinsics(np.asarray(pil_image))

# ---- job store + single-flight lock ------------------------------------------
JOBS = {}
JOBS_LOCK = threading.Lock()
GEN_LOCK = threading.Lock()     # one generation at a time on the shared GPU

def _new_id():
    return "%s_%s_%s_%s" % (VIDEO_PREFIX, int(time.time()),
                            os.getpid() % 1000,
                            random.randint(1000, 9999))

def _run_job(job_id, cfg):
    """Worker: clamp parameters, sample, decode, write the mp4, update state."""
    job_t0 = time.time()
    def _set(status, **kw):
        with JOBS_LOCK:
            JOBS[job_id].update({"status": status})
            JOBS[job_id].update(kw)

    GEN_LOCK.acquire()
    try:
        _set("running")
        first_path = cfg["first"]
        image = Image.open(first_path).convert("RGB")
        prompt = (cfg["prompt"] or "camera move").strip()

        # camera trajectory: WASD/IJKL DSL or a base64 (F,4,4) .npy
        if cfg.get("camera_b64"):
            raw = base64.b64decode(cfg["camera_b64"])
            c2w_full = np.load(io.BytesIO(raw)).astype(np.float32)
            if c2w_full.ndim != 3 or c2w_full.shape[1:] != (4, 4):
                raise ValueError("camera_b64 must decode to an (F,4,4) .npy")
        else:
            action = cfg.get("action") or "none-41"
            c2w_full = action_string_to_c2w(
                action,
                translation_speed=float(cfg.get("translation_speed", 0.05)),
                rotation_speed_deg=float(cfg.get("rotation_speed_deg", 1.2)),
            )

        n_upper = c2w_full.shape[0]
        if n_upper < 9:
            raise ValueError("camera trajectory too short: need >= 9 frames "
                             "(8k+1); got %d -- use a longer action string or .npy"
                             % n_upper)
        req_frames = int(cfg.get("num_frames") or DEFAULT_FRAMES)
        num_frames = _snap_num_frames(min(max(9, req_frames), n_upper),
                                      stride=8, upper_bound=n_upper)
        num_frames = int(min(num_frames, n_upper))
        c2w = c2w_full[:num_frames]
        log("[%s] frames=%d (requested %d, snapped 8k+1)" %
            (job_id, num_frames, req_frames))

        cropped, src_size, resized_size, crop_offset = resize_and_center_crop(image)

        if cfg.get("intrinsics"):
            intr_one = np.asarray(cfg["intrinsics"], dtype=np.float32)
        else:
            # Estimate on the ORIGINAL image, then map to the cropped pixel grid
            # (matches the upstream CLI/Space: intrinsics are defined pre-crop).
            intr_one = _compute_intrinsics(image)
        intr_src = np.broadcast_to(intr_one, (num_frames, 4)).copy()
        intrinsics_vec4 = transform_intrinsics_for_crop(
            intr_src, src_size, resized_size, crop_offset)

        params = GenerationParams(
            num_frames=num_frames,
            fps=int(cfg.get("fps") or DEFAULT_FPS),
            step=int(cfg.get("steps") or DEFAULT_STEPS),
            cfg_scale=float(cfg.get("cfg_scale", 5.0)),
            seed=int(cfg.get("seed") or random.randint(0, 2 ** 31 - 1)),
            sampling_algo="flow_euler_ltx",
        )

        log("[%s] sampling %d frames x %d steps @ %dfps ..." %
            (job_id, num_frames, params.step, params.fps))
        tg = time.time()
        out = PIPELINE.generate(cropped, prompt, c2w, intrinsics_vec4, params)
        video_hwc = out["video"]
        elapsed = round(time.time() - tg, 1)
        log("[%s] denoise+decode done in %.1fs" % (job_id, elapsed))

        if cfg.get("show_overlay"):
            try:
                from diffusion.utils.action_overlay import apply_overlay
                video_hwc = apply_overlay(video_hwc, out["c2w"])
            except Exception as _e:
                log("[%s] overlay skipped (%s)" % (job_id, _e))

        mp4 = os.path.join(VIDEO_DIR, job_id + ".mp4")
        import imageio.v3 as iio
        iio.imwrite(mp4, video_hwc, fps=params.fps)
        log("[%s] wrote %s (%.1f MB, %d frames)" %
            (job_id, mp4, os.path.getsize(mp4) / 1e6, video_hwc.shape[0]))

        with JOBS_LOCK:
            JOBS[job_id].update({
                "status": "completed",
                "elapsed_s": round(time.time() - job_t0, 1),
                "mp4": mp4,
                "frames": int(video_hwc.shape[0]),
                "fps": params.fps,
                "prompt": prompt,
            })
    except Exception as _e:
        import traceback
        traceback.print_exc()
        _set("failed", error=str(_e))
    finally:
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        try:
            GEN_LOCK.release()
        except Exception:
            pass

# ---- HTTP server -------------------------------------------------------------
AUTH_USER = "__AUTH_USER__" or os.environ.get("CLUSTER_AUTH_USER", "")
AUTH_PASS = "__AUTH_PASS__" or os.environ.get("CLUSTER_AUTH_PASS", "")
AUTH_KEY = "__AUTH_KEY__" or os.environ.get("CLUSTER_API_KEY", "")
AUTH_ENABLED = bool((AUTH_USER and AUTH_PASS) or AUTH_KEY)

HTML_PAGE = """<!doctype html><html><head><meta charset="utf-8">
<title>SANA-WM -- camera-controlled image-to-video</title>
<style>
body{font-family:system-ui,sans-serif;max-width:980px;margin:2rem auto;padding:0 1rem;background:#0d1117;color:#e6edf3}
h1{font-size:1.6rem} .row{display:flex;gap:1rem;flex-wrap:wrap}
.card{flex:1;min-width:320px;background:#161b22;border:1px solid #30363d;border-radius:10px;padding:1rem}
label{display:block;margin:.6rem 0 .25rem;color:#8b949e;font-size:.85rem}
input,textarea,select{width:100%;box-sizing:border-box;background:#0d1117;color:#e6edf3;border:1px solid #30363d;border-radius:6px;padding:.45rem}
textarea{height:5rem}
.kbd{display:inline-block;background:#21262d;border:1px solid #30363d;border-radius:6px;padding:.35rem .6rem;margin:.2rem;cursor:pointer;font-size:.85rem}
.kbd:hover{background:#1f6feb33}
button.gen{margin-top:1rem;width:100%;padding:.7rem;background:#238636;color:white;border:0;border-radius:8px;font-size:1rem;cursor:pointer}
button.gen:disabled{opacity:.5}
#status{margin-top:.8rem;font-family:ui-monospace,monospace;font-size:.85rem;white-space:pre-wrap;color:#7ee787}
video{width:100%;margin-top:1rem;border-radius:8px}
a{color:#58a6ff}
</style></head><body>
<h1>🌍 SANA-WM — Camera-Controlled World Model</h1>
<p>Image-to-video with 6-DoF camera control (<b>__MODEL_ALIAS__</b>).
Stage-1 DiT + Sana VAE decode (no refiner) on Kaggle dual-T4.
Fixed output: <b>704 × 1280</b>.</p>
<div class="row">
<div class="card">
<label>First frame (single image)</label>
<input type="file" id="img" accept="image/*">
<img id="preview" style="width:100%;margin-top:.5rem;border-radius:6px;display:none">
<label>Prompt</label>
<textarea id="prompt" placeholder="A first-person view from a still camera; the scene slowly reveals depth as we dolly forward..."></textarea>
<label>Action DSL (WASD/IJKL). Quick-add:</label>
<div id="quick">
<span class="kbd" onclick="add('w-20')">w-20</span>
<span class="kbd" onclick="add('s-20')">s-20</span>
<span class="kbd" onclick="add('j-20')">j-20</span>
<span class="kbd" onclick="add('l-20')">l-20</span>
<span class="kbd" onclick="add('i-20')">i-20</span>
<span class="kbd" onclick="add('k-20')">k-20</span>
<span class="kbd" onclick="add('jw-20')">jw-20</span>
<span class="kbd" onclick="add('w-80,jw-40,w-40')">w-80,jw-40,w-40</span>
</div>
<input id="action" value="w-40,jw-24,w-40">
<label>frames (auto-snapped to 8k+1)</label>
<input id="frames" type="number" value="__SANA_DEFAULT_FRAMES__" min="9" max="161" step="8">
<label>fps</label>
<input id="fps" type="number" value="__SANA_DEFAULT_FPS__">
<label>DiT steps</label>
<input id="steps" type="number" value="__SANA_DEFAULT_STEPS__">
<label>cfg scale</label>
<input id="cfg" type="number" step="0.1" value="5.0">
<label>seed</label>
<input id="seed" type="number" value="42">
<label><input id="overlay" type="checkbox"> composite WASD overlay</label>
<button class="gen" id="go" onclick="generate()">Generate video</button>
<div id="status"></div>
</div>
</div>
<script>
let IMG='';
document.getElementById('img').onchange=e=>{
  const f=e.target.files[0]; if(!f)return;
  const r=new FileReader();
  r.onload=()=>{ IMG=r.result.split(',')[1];
    document.getElementById('preview').src=r.result;
    document.getElementById('preview').style.display='block'; };
  r.readAsDataURL(f);
};
function add(s){ const el=document.getElementById('action');
  el.value = el.value.trim() ? el.value.trim()+','+s : s; }
async function generate(){
  const st=document.getElementById('status');
  const go=document.getElementById('go');
  if(!IMG){ st.textContent='Please choose a first-frame image.'; return; }
  go.disabled=true;
  const body={ image_b64: IMG, prompt: document.getElementById('prompt').value,
    action: document.getElementById('action').value.trim(),
    num_frames: parseInt(document.getElementById('frames').value),
    fps: parseInt(document.getElementById('fps').value),
    steps: parseInt(document.getElementById('steps').value),
    cfg_scale: parseFloat(document.getElementById('cfg').value),
    seed: parseInt(document.getElementById('seed').value),
    show_overlay: document.getElementById('overlay').checked };
  try{
    st.textContent='Submitting job...';
    let r=await fetch('/v1/videos/generations',{method:'POST',
      headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
    let j=await r.json();
    if(!j.id) throw new Error(JSON.stringify(j));
    const vid=document.createElement('video'); vid.controls=true;
    const t0=Date.now();
    while(true){
      r=await fetch('/v1/videos/'+j.id); j=await r.json();
      st.textContent='id='+j.id+' status='+j.status+' '+
        Math.round((Date.now()-t0)/1000)+'s elapsed';
      if(j.status==='completed'){ vid.src='/video/'+j.id+'.mp4';
        document.body.appendChild(vid); st.textContent+=' -> done';
        break; }
      if(j.status==='failed'){ st.textContent+=' FAILED: '+j.error; break; }
      await new Promise(x=>setTimeout(x,5000));
    }
  }catch(e){ st.textContent='Error: '+e.message; }
  finally{ go.disabled=false; }
}
</script></body></html>"""

class SanaHandler(http.server.BaseHTTPRequestHandler):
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
                import binascii
                u, p = base64.b64decode(auth[6:].strip()).decode("utf-8").split(":", 1)
                if u == AUTH_USER and p == AUTH_PASS:
                    return True
            except Exception:
                pass
        elif auth.startswith("Bearer "):
            tok = auth[7:].strip()
            if (AUTH_KEY and tok == AUTH_KEY) or (AUTH_PASS and tok == AUTH_PASS):
                return True
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="AI Cluster Protected"')
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(b'{"error": "Unauthorized"}\n')
        return False

    def _json(self, code, payload):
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
        if path in ("", "/index.html"):
            body = HTML_PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path in ("/health", "/v1/health"):
            self._json(200, {"status": "ok", "model": MODEL_ALIAS,
                             "type": "image-to-video",
                             "stopping": STOP_REQUESTED.is_set()})
        elif path in ("/models", "/v1/models"):
            self._json(200, {"data": [{"id": MODEL_ALIAS, "object": "model",
                                       "type": "image-to-video"}]})
        elif (path.startswith("/v1/videos/") and len(path.split("/")) == 4
              and path != "/v1/videos/last"):
            jid = path.split("/")[3]
            with JOBS_LOCK:
                job = dict(JOBS.get(jid, {}))
            if not job:
                return self._json(404, {"error": "no such job"})
            self._json(200, {k: job.get(k) for k in
                             ("id", "status", "error", "elapsed_s", "frames",
                              "fps", "prompt")})
        elif path.startswith("/video/") and path.endswith(".mp4"):
            jid = path[len("/video/"):-len(".mp4")]
            mp4 = None
            with JOBS_LOCK:
                j = JOBS.get(jid, {})
                if j.get("status") == "completed":
                    mp4 = j.get("mp4")
            if not mp4 or not os.path.exists(mp4):
                return self._json(404, {"error": "video not ready or missing"})
            data = open(mp4, "rb").read()
            self.send_response(200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(data)
        elif path in ("/last_video", "/v1/videos/last"):
            latest = None
            with JOBS_LOCK:
                done = [jid for jid, j in JOBS.items()
                        if j.get("status") == "completed"]
                if done:
                    latest = max(done, key=lambda jid: JOBS[jid].get("t0", 0))
            if latest:
                self._json(200, {"id": latest,
                                 "url": "/video/%s.mp4" % latest})
            else:
                self._json(404, {"error": "no completed video yet"})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if not self._check_auth(): return
        path = self.path.split("?")[0].rstrip("/")
        clen = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(clen) if clen > 0 else b"{}"
        try:
            req = json.loads(raw.decode("utf-8"))
        except Exception:
            return self._json(400, {"error": "invalid JSON"})
        if path not in ("/v1/videos/generations", "/generate"):
            return self._json(404, {"error": "not found"})

        image_b64 = req.get("image_b64") or req.get("image")
        if not image_b64:
            return self._json(400, {"error": "image_b64 is required"})
        if image_b64.startswith("data:"):
            image_b64 = image_b64.split(",", 1)[1]
        try:
            img_bytes = base64.b64decode(image_b64)
        except Exception:
            return self._json(400, {"error": "image_b64 not valid base64"})
        job_id = _new_id()
        first = os.path.join(VIDEO_DIR, job_id + "_first.png")
        with open(first, "wb") as f:
            f.write(img_bytes)
        cfg = dict(req)
        cfg["first"] = str(first)
        with JOBS_LOCK:
            JOBS[job_id] = {"id": job_id, "status": "queued",
                            "t0": time.time()}
        threading.Thread(target=_run_job, args=(job_id, cfg), daemon=True).start()
        log("job queued:", job_id)
        return self._json(202, {"id": job_id, "status": "queued"})

server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), SanaHandler)
threading.Thread(target=server.serve_forever, daemon=True).start()
log("SANA-WM video server listening on port", PORT)

# ---- cloudflared -------------------------------------------------------------
CF = "/kaggle/temp/cloudflared"
if not os.path.exists(CF):
    subprocess.run(["curl", "-4", "-fSL", "--retry", "3", "-o", CF,
                    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"],
                   check=True)
    os.chmod(CF, 0o755)

def _try_quick_tunnel(url, log_path, loops=180):
    fh = open(log_path, "w")
    proc = subprocess.Popen([CF, "tunnel", "--no-autoupdate", "--url", url],
                            stdout=fh, stderr=subprocess.STDOUT)
    for attempt in range(loops):
        time.sleep(2)
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com",
                      open(log_path).read())
        if m:
            return m.group(0)
        if attempt % 30 == 29:
            print(f"  ... still waiting for tunnel ({attempt+1}/{loops})", flush=True)
    proc.kill()
    return None

def start_tunnel(url, log_path):
    first = _try_quick_tunnel(url, log_path, loops=40)
    if first:
        return first
    for attempt in range(2, 7):
        log("tunnel attempt", attempt)
        got = _try_quick_tunnel(url, log_path)
        if got:
            return got
        time.sleep(15 * attempt)
    return None

CF_TOKEN = "__CLOUDFLARE_TUNNEL_TOKEN__" or os.environ.get("CLOUDFLARE_TUNNEL_TOKEN", "")
STATIC_URL = "__STATIC_URL__" or os.environ.get("CLUSTER_URL", "")
USE_NAMED_TUNNEL = os.environ.get("USE_NAMED_TUNNEL", "0") == "1"

def start_public_tunnel(url, log_path):
    if CF_TOKEN and USE_NAMED_TUNNEL:
        fh = open(log_path, "w")
        proc = subprocess.Popen([CF, "tunnel", "--no-autoupdate", "run",
                                 "--token", CF_TOKEN, "--url", url],
                                stdout=fh, stderr=subprocess.STDOUT)
        time.sleep(5)
        if proc.poll() is not None:
            raise RuntimeError("named tunnel exited immediately")
        return STATIC_URL or "https://ai.883742.xyz"
    return start_tunnel(url, log_path)

# control server (cell 4 watches STOP_REQUESTED and exits cleanly)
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
            self._send(200, {"ok": True})
        else:
            self._send(404, {"ok": False})
    def do_POST(self): self.do_GET()

ctl = http.server.ThreadingHTTPServer(("127.0.0.1", CTL_PORT), Ctl)
threading.Thread(target=ctl.serve_forever, daemon=True).start()

public_url = start_public_tunnel("http://127.0.0.1:%d" % PORT,
                                 os.path.join(WORK, "cf.log"))
control_url = start_tunnel("http://127.0.0.1:%d" % CTL_PORT,
                           os.path.join(WORK, "cf-ctl.log"))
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
print("Web UI        : %s" % public_url)
print("Gen API       : POST %s/v1/videos/generations" % public_url)
print("Job poll      : GET  %s/v1/videos/<id>" % public_url)
print("Video file    : GET  %s/video/<id>.mp4" % public_url)
print("Health        : %s/health" % public_url)
print("Stop from PC  : ctr.sh stop")
'''

CELL_SANA_KEEPALIVE = r'''
# --- Cell 4: keep the server alive (stop via control tunnel) ----------------
import time, urllib.request, subprocess

PORT = int("__PORT__")
SERVE_MINUTES = int("__SERVE_MINUTES__")
url = open("/kaggle/working/CONTROL_URL.txt").read().strip()
print("serving SANA-WM for ~%d minutes at %s" % (SERVE_MINUTES, url), flush=True)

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
        with urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT,
                                    timeout=5) as r:
            st = str(r.status)
    except Exception as e:
        st = "err %s" % e
    if minute % 3 == 0:
        print("[%dm] health=%s CONTROL_URL=%s" % (minute, st, url), flush=True)
        try:
            gpu = subprocess.run(["nvidia-smi",
                                  "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                                  "--format=csv,noheader"],
                                 capture_output=True, text=True).stdout.strip()
            print(gpu, flush=True)
        except Exception:
            pass

print("SERVE_WINDOW_COMPLETE", flush=True)
'''