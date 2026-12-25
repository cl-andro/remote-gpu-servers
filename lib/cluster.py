#!/usr/bin/env python3
"""cluster — control a Kaggle-hosted inference server from your PC.

The model runs on Kaggle. This script only sends HTTP requests to the public
tunnel URL, so nothing large is ever downloaded locally.

Typical flow
------------
    ./ctr.sh push          # push the kernel to Kaggle and start it
    ./ctr.sh url           # read the public tunnel URL out of the run logs
    python3 lib/cluster.py health
    python3 lib/cluster.py chat "Explain gated delta networks in two sentences."
    python3 lib/cluster.py chat --no-think "2+2?"
    python3 lib/cluster.py stream "Write a haiku about GPUs."
    python3 lib/cluster.py tools "What's the weather in Paris and Tokyo?"

URL resolution order: --url flag > $CLUSTER_URL > url.txt in the project dir.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

env_path = os.path.join(ROOT, ".env")
if os.path.exists(env_path):
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip("'\"")
            if k not in os.environ and v:
                os.environ[k] = v

TIMEOUT = int(os.environ.get("CLUSTER_TIMEOUT") or os.environ.get("SALUKI_TIMEOUT", "600"))
DEFAULT_MODEL = os.environ.get("CLUSTER_MODEL", "model")
# `--project <dir>` points at the project folder that owns url.txt.
PROJECT = os.environ.get("CLUSTER_PROJECT", "")


def url_file() -> str:
    if PROJECT:
        return os.path.join(PROJECT, "url.txt")
    return os.path.join(ROOT, "url.txt")

RESET = "\033[0m"
DIM = "\033[2m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"


def resolve_url(explicit: str | None) -> str:
    url = explicit or os.environ.get("CLUSTER_URL") or os.environ.get("SALUKI_URL") or ""
    path = url_file()
    if not url and os.path.exists(path):
        url = open(path).read().strip()
    if not url:
        sys.exit(
            "No server URL.\n"
            "  - run './ctr.sh url' to fetch it from the Kaggle logs, or\n"
            "  - pass --url https://xxxx.trycloudflare.com, or\n"
            "  - export CLUSTER_URL=..."
        )
    return url.rstrip("/")


def auth_headers() -> dict[str, str]:
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) cluster/1.0"}
    user = os.environ.get("CLUSTER_AUTH_USER")
    passwd = os.environ.get("CLUSTER_AUTH_PASS")
    api_key = os.environ.get("CLUSTER_API_KEY")
    if user and passwd:
        import base64
        token = base64.b64encode(f"{user}:{passwd}".encode()).decode()
        headers["Authorization"] = f"Basic {token}"
    elif api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def authed_request(url: str, data: bytes | None = None, headers: dict | None = None, method: str | None = None) -> urllib.request.Request:
    h = dict(headers or {})
    h.update(auth_headers())
    return urllib.request.Request(url, data=data, headers=h, method=method)


def post_stream(url: str, payload: dict, show_reasoning: bool = True) -> None:
    """Streaming SSE request to an OpenAI-compatible endpoint."""
    data = json.dumps(payload).encode()
    req = authed_request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    thinking = False
    saw_reason = False
    out_parts: list[str] = []
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            chunk = line[5:].strip()
            if chunk == "[DONE]":
                break
            try:
                obj = json.loads(chunk)
            except json.JSONDecodeError:
                continue
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            reason = delta.get("reasoning_content")
            content = delta.get("content")
            if reason and show_reasoning:
                if not thinking:
                    # dim once at the start; a reset per token would fragment words
                    sys.stdout.write(f"{DIM}[thinking] ")
                    thinking = True
                saw_reason = True
                sys.stdout.write(reason)
            if content:
                if thinking:
                    sys.stdout.write(f"{RESET}\n")
                    thinking = False
                out_parts.append(content)
                sys.stdout.write(content)
            sys.stdout.flush()
    if thinking:
        sys.stdout.write(RESET)
    print()
    return "".join(out_parts)


def cmd_health(a) -> None:
    url = resolve_url(a.url)
    with urllib.request.urlopen(authed_request(f"{url}/health"), timeout=30) as r:
        print(f"{GREEN}{r.status}{RESET} {r.read().decode()}")


def cmd_props(a) -> None:
    url = resolve_url(a.url)
    with urllib.request.urlopen(authed_request(f"{url}/props"), timeout=30) as r:
        print(json.dumps(json.load(r), indent=2))


def cmd_models(a) -> None:
    url = resolve_url(a.url)
    with urllib.request.urlopen(authed_request(f"{url}/v1/models"), timeout=30) as r:
        print(json.dumps(json.load(r), indent=2))


def cmd_slots(a) -> None:
    url = resolve_url(a.url)
    with urllib.request.urlopen(authed_request(f"{url}/slots"), timeout=30) as r:
        print(json.dumps(json.load(r), indent=2))


def cmd_reset(a) -> None:
    url = resolve_url(a.url)
    req = authed_request(f"{url}/reset", data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            print(f"{GREEN}{r.status}{RESET} {r.read().decode().strip()}")
    except Exception as e:
        sys.exit(f"Failed to reset server: {e}")


def build_messages(system: str | None, prompt: str, history: list) -> list:
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.extend(history)
    msgs.append({"role": "user", "content": prompt})
    return msgs


def run_chat(a, history: list) -> None:
    url = resolve_url(a.url)
    payload = {
        "model": a.model,
        "messages": build_messages(a.system, a.prompt, history),
        "temperature": a.temperature,
        "top_p": a.top_p,
        "max_tokens": a.max_tokens,
        "stream": True,
        "cache_prompt": True,
    }
    if a.no_think:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    post_stream(url + "/v1/chat/completions", payload, show_reasoning=not a.no_think)


def cmd_chat(a) -> None:
    run_chat(a, [])


def cmd_tools(a) -> None:
    """Demonstrate the tool-calling path this model is tuned for."""
    url = resolve_url(a.url)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    payload = {
        "model": a.model,
        "messages": [{"role": "user", "content": a.prompt}],
        "tools": tools,
        "tool_choice": "auto",
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": False,
    }
    req = authed_request(
        url + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        obj = json.load(r)
    msg = obj["choices"][0]["message"]
    if msg.get("tool_calls"):
        for tc in msg["tool_calls"]:
            fn = tc["function"]
            print(f"{GREEN}tool_call{RESET}: {fn['name']}({fn['arguments']})")
    else:
        print(f"{YELLOW}no tool call{RESET}")
    if msg.get("content"):
        print("content:", msg["content"])


def cmd_tokenize(a) -> None:
    url = resolve_url(a.url)
    payload = {"content": a.text, "add_special": False}
    req = authed_request(
        url + "/tokenize",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        obj = json.load(r)
    print("n_tokens:", len(obj.get("tokens", [])))
    print(obj.get("tokens"))


def cmd_gen(a) -> None:
    """Generate an image from a prompt via /v1/images/generations."""
    import base64
    url = resolve_url(a.url)
    payload = {
        "prompt": a.prompt,
        "size": a.size or "1024x1024",
        "n": 1,
        "response_format": "b64_json",
        "use_kv_cache": False,
    }
    if getattr(a, "steps", None) is not None:
        payload["steps"] = int(a.steps)
    if getattr(a, "seed", None) is not None:
        payload["seed"] = int(a.seed)
    if getattr(a, "guidance_scale", None) is not None:
        payload["guidance_scale"] = float(a.guidance_scale)
    if getattr(a, "img_guidance_scale", None) is not None:
        payload["img_guidance_scale"] = float(a.img_guidance_scale)
    if getattr(a, "max_input_image_size", None) is not None:
        payload["max_input_image_size"] = int(a.max_input_image_size)
    if getattr(a, "offload_model", None) is not None:
        payload["offload_model"] = bool(a.offload_model)
    if getattr(a, "image", None):
        import mimetypes
        encoded = []
        max_dim = int(getattr(a, "max_input_image_size", None) or 512)
        for p in a.image:
            if os.path.exists(p):
                mime = mimetypes.guess_type(p)[0] or "image/png"
                try:
                    from PIL import Image
                    import io
                    im = Image.open(p)
                    if max(im.size) > max_dim:
                        im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
                        buf = io.BytesIO()
                        im.save(buf, format="PNG")
                        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
                        mime = "image/png"
                    else:
                        with open(p, "rb") as f:
                            b64 = base64.b64encode(f.read()).decode("utf-8")
                except Exception:
                    with open(p, "rb") as f:
                        b64 = base64.b64encode(f.read()).decode("utf-8")
                encoded.append(f"data:{mime};base64,{b64}")
            else:
                encoded.append(p)
        payload["input_images"] = encoded

    def _encode_img(p, max_dim=512):
        if not p:
            return None
        if os.path.exists(p):
            import mimetypes, io
            from PIL import Image
            mime = mimetypes.guess_type(p)[0] or "image/png"
            try:
                im = Image.open(p)
                if max(im.size) > max_dim:
                    im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
                    buf = io.BytesIO()
                    im.save(buf, format="PNG")
                    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
                    return f"data:image/png;base64,{b64}"
                with open(p, "rb") as f:
                    b64 = base64.b64encode(f.read()).decode("utf-8")
                return f"data:{mime};base64,{b64}"
            except Exception:
                with open(p, "rb") as f:
                    b64 = base64.b64encode(f.read()).decode("utf-8")
                return f"data:{mime};base64,{b64}"
        return p

    if getattr(a, "face_left", None):
        payload["face_left"] = _encode_img(a.face_left)
    if getattr(a, "face_right", None):
        payload["face_right"] = _encode_img(a.face_right)
    if getattr(a, "face", None):
        payload["face_images"] = [_encode_img(x) for x in a.face]

    print(f"{CYAN}generating image{RESET} ({payload['size']}) -> {a.out} ...")
    data = json.dumps(payload).encode()
    req = authed_request(
        f"{url}/v1/images/generations",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    initial_hash = None
    try:
        init_req = authed_request(f"{url}/last_image", headers={}, method="GET")
        with urllib.request.urlopen(init_req, timeout=10) as p_init:
            if p_init.status == 200:
                import hashlib
                initial_hash = hashlib.sha256(p_init.read()).hexdigest()
    except Exception:
        pass

    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            res = json.load(resp)
            b64_data = res["data"][0]["b64_json"]
            img_bytes = base64.b64decode(b64_data)
            out_path = a.out or "output.png"
            with open(out_path, "wb") as f:
                f.write(img_bytes)
            print(f"{GREEN}saved image{RESET} ({len(img_bytes)} bytes) to: {out_path}")
            return
    except urllib.error.HTTPError as e:
        if e.code == 524:
            print(f"{YELLOW}Cloudflare connection timed out (524), but generation is running on Kaggle GPU!{RESET}")
            print(f"{CYAN}Polling for completed image from Kaggle...{RESET}")
            import time, hashlib
            out_path = a.out or "output.png"
            for poll_idx in range(180):
                time.sleep(10)
                try:
                    poll_req = authed_request(f"{url}/last_image", headers={}, method="GET")
                    with urllib.request.urlopen(poll_req, timeout=30) as p_resp:
                        if p_resp.status == 200:
                            img_bytes = p_resp.read()
                            if len(img_bytes) > 2000:
                                cur_hash = hashlib.sha256(img_bytes).hexdigest()
                                if initial_hash is None or cur_hash != initial_hash:
                                    with open(out_path, "wb") as f:
                                        f.write(img_bytes)
                                    print(f"{GREEN}saved image{RESET} ({len(img_bytes)} bytes) to: {out_path}")
                                    return
                except Exception:
                    pass
                if poll_idx % 3 == 0:
                    print(f"{DIM}still generating on GPU... ({poll_idx * 10 + 10}s elapsed){RESET}")
            print(f"{RED}Timed out waiting for generated image{RESET}", file=sys.stderr)
            sys.exit(1)
        raise


def cmd_parse(a) -> None:
    """Parse document/image using Nemotron-3.5-Parse OCR server."""
    import base64, mimetypes
    url = resolve_url(a.url)
    img_path = a.image
    if not os.path.exists(img_path):
        sys.exit(f"Image file not found: {img_path}")
    mime = mimetypes.guess_type(img_path)[0] or "image/png"
    with open(img_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    payload = {
        "image": f"data:{mime};base64,{b64}",
        "prompt": getattr(a, "prompt", None) or "",
        "mode": getattr(a, "mode", "markdown"),
    }
    if getattr(a, "max_tokens", None):
        payload["max_new_tokens"] = int(a.max_tokens)
    req = authed_request(
        f"{url}/v1/parse",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        res = json.loads(r.read().decode())
    out_text = res.get("raw" if getattr(a, "raw", False) else "text", "")
    print(out_text)
    if getattr(a, "out", None):
        with open(a.out, "w") as f:
            f.write(out_text)
        print(f"\n{GREEN}Saved output to {a.out}{RESET}")


def cmd_docling(a) -> None:
    """Convert a page image (or one PDF page) to DocLang/Markdown via Granite-Docling-V2."""
    import base64, mimetypes, io
    url = resolve_url(a.url)
    img_path = a.image
    if not os.path.exists(img_path):
        sys.exit(f"Image file not found: {img_path}")

    mime = mimetypes.guess_type(img_path)[0] or "image/png"
    data = None
    page_no = int(getattr(a, "page", 0) or 0)
    if img_path.lower().endswith(".pdf") or mime == "application/pdf":
        try:
            import pypdfium2 as pdfium
        except ImportError:
            sys.exit("PDF input needs pypdfium2:  pip install pypdfium2")
        pdf = pdfium.PdfDocument(img_path)
        bitmap = pdf[page_no].render(scale=144 / 72).to_pil()
        buf = io.BytesIO()
        bitmap.save(buf, format="PNG")
        data = buf.getvalue()
        mime = "image/png"
        print(f"{DIM}rendered PDF page {page_no} at 144 DPI{RESET}", file=sys.stderr)
    if data is None:
        with open(img_path, "rb") as f:
            data = f.read()

    b64 = base64.b64encode(data).decode("utf-8")
    prompt = getattr(a, "prompt", None) or "<doclang>"
    payload = {
        "model": a.model,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
            {"type": "text", "text": prompt},
        ]}],
        "temperature": 0.0,
        "max_tokens": int(getattr(a, "max_tokens", 16384) or 16384),
        "skip_special_tokens": False,
    }

    def _post(body):
        req = authed_request(
            f"{url}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=1800) as r:
            return json.loads(r.read().decode())

    try:
        res = _post(payload)
    except urllib.error.HTTPError as e:
        # Some vLLM builds reject skip_special_tokens on chat completions.
        if e.code != 400:
            raise
        payload.pop("skip_special_tokens", None)
        res = _post(payload)
    if "error" in res:
        sys.exit(f"Error: {res['error']}")
    try:
        doclang = res["choices"][0]["message"]["content"]
    except Exception:
        sys.exit(f"Unexpected response: {json.dumps(res)[:800]}")

    out_text = doclang
    if not getattr(a, "raw", False):
        try:
            from docling_core.transforms.deserializer.doclang import DocLangDocDeserializer
            document = DocLangDocDeserializer().deserialize_str(doclang)
            out_text = document.export_to_markdown()
            print(f"{DIM}(DocLang converted to Markdown; use --raw for the raw tags){RESET}",
                  file=sys.stderr)
        except Exception as e:
            print(f"{DIM}(docling-core export unavailable: {e}; printing raw DocLang){RESET}",
                  file=sys.stderr)
    print(out_text)
    if getattr(a, "out", None):
        with open(a.out, "w") as f:
            f.write(out_text)
        print(f"\n{GREEN}Saved output to {a.out}{RESET}")


def cmd_tts(a) -> None:
    """Synthesize speech using Ming-3.0-TTS server."""
    import base64
    url = resolve_url(a.url)
    payload = {
        "text": a.text,
        "language": getattr(a, "language", "English"),
        "response_format": "wav",
    }
    if getattr(a, "prompt_audio", None) and os.path.exists(a.prompt_audio):
        with open(a.prompt_audio, "rb") as f:
            payload["prompt_audio"] = base64.b64encode(f.read()).decode("utf-8")
        if getattr(a, "prompt_text", None):
            payload["prompt_text"] = a.prompt_text

    req = authed_request(
        f"{url}/v1/tts",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        res = json.loads(r.read().decode())
    b64_data = res.get("audio_b64", "")
    if not b64_data:
        sys.exit(f"Error: {res.get('error', 'no audio returned')}")
    audio_bytes = base64.b64decode(b64_data)
    out_file = getattr(a, "out", "speech.wav") or "speech.wav"
    with open(out_file, "wb") as f:
        f.write(audio_bytes)
    print(f"{GREEN}Saved {len(audio_bytes)} bytes audio ({res.get('sample_rate', 44100)} Hz) to: {out_file}{RESET}")
    print(f"{DIM}Synthesis completed in {res.get('elapsed_seconds', 0)}s{RESET}")


def cmd_video(a) -> None:
    """Generate a camera-controlled image-to-video clip via SANA-WM."""
    import base64, io
    import time as _time
    url = resolve_url(a.url)
    img_path = a.image
    if not os.path.exists(img_path):
        sys.exit(f"Image file not found: {img_path}")
    # Downscale very large inputs so the upload stays light; the server crops
    # to 704x1280 anyway (aspect-preserving resize + center-crop).
    try:
        from PIL import Image
        im = Image.open(img_path).convert("RGB")
        if max(im.size) > 1920:
            im.thumbnail((1920, 1920), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        img_bytes = buf.getvalue()
    except Exception:
        with open(img_path, "rb") as f:
            img_bytes = f.read()

    payload = {
        "image_b64": base64.b64encode(img_bytes).decode("utf-8"),
        "prompt": a.prompt or "camera move",
        "num_frames": int(a.num_frames),
        "fps": int(a.fps),
        "steps": int(a.steps),
        "cfg_scale": float(a.cfg_scale),
        "seed": int(a.seed),
        "show_overlay": bool(getattr(a, "overlay", False)),
    }
    if getattr(a, "action", None):
        payload["action"] = a.action
        payload["translation_speed"] = float(getattr(a, "translation_speed", 0.05))
        payload["rotation_speed_deg"] = float(getattr(a, "rotation_speed_deg", 1.2))
    elif getattr(a, "camera", None):
        if not os.path.exists(a.camera):
            sys.exit(f"Camera .npy not found: {a.camera}")
        with open(a.camera, "rb") as f:
            payload["camera_b64"] = base64.b64encode(f.read()).decode("utf-8")
    else:
        payload["action"] = "w-40,jw-24,w-40"   # gentle dolly + yaw default
    if getattr(a, "intrinsics", None):
        try:
            import numpy as _np
            arr = _np.load(a.intrinsics)
            if arr.shape == (3, 3):
                payload["intrinsics"] = [float(arr[0, 0]), float(arr[1, 1]),
                                         float(arr[0, 2]), float(arr[1, 2])]
            elif arr.shape == (4,):
                payload["intrinsics"] = [float(x) for x in arr]
            else:
                print(f"{RED}unsupported intrinsics shape {arr.shape}; "
                      f"expected (4,) or (3,3); ignoring{RESET}", file=sys.stderr)
        except Exception as _e:
            print(f"{RED}intrinsics file failed: {_e}; ignoring{RESET}", file=sys.stderr)

    print(f"{CYAN}submitting video job{RESET} frames~{payload['num_frames']} "
          f"steps={payload['steps']} -> {a.out} ...")
    req = authed_request(f"{url}/v1/videos/generations",
                         data=json.dumps(payload).encode("utf-8"),
                         headers={"Content-Type": "application/json"},
                         method="POST")
    job_id = None
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            res = json.load(r)
        job_id = res.get("id")
    except urllib.error.HTTPError as e:
        if e.code != 524:
            raise
        print(f"{YELLOW}gateway timed out on submit; generation is still running "
              f"on Kaggle — looking up the latest job{RESET}")
    if not job_id:
        # Fall back: the server exposes /last_video as the most recent job.
        try:
            prev = authed_request(f"{url}/v1/videos/last", headers={}, method="GET")
            with urllib.request.urlopen(prev, timeout=30) as r:
                job_id = json.load(r).get("id")
        except Exception:
            pass
    if not job_id:
        sys.exit("could not obtain a job id from the video server")
    print(f"{DIM}job {job_id} queued; polling...{RESET}")

    out_path = a.out or "sana_wm.mp4"
    start = _time.time()
    timeout_s = int(os.environ.get("CLUSTER_VIDEO_TIMEOUT", "2700"))
    while _time.time() - start < timeout_s:
        _time.sleep(10)
        try:
            q = authed_request(f"{url}/v1/videos/{job_id}", headers={}, method="GET")
            with urllib.request.urlopen(q, timeout=30) as r:
                st = json.load(r)
        except Exception as _e:
            print(f"{DIM}[{int(_time.time() - start)}s] poll error: {_e}{RESET}")
            continue
        s = st.get("status")
        print(f"{DIM}[{int(_time.time() - start)}s] {s}{RESET}")
        if s == "completed":
            vreq = authed_request(f"{url}/video/{job_id}.mp4", headers={}, method="GET")
            with urllib.request.urlopen(vreq, timeout=900) as r:
                data = r.read()
            with open(out_path, "wb") as f:
                f.write(data)
            print(f"{GREEN}saved video{RESET} ({len(data)} bytes, "
                  f"{st.get('frames')} frames @ {st.get('fps')}fps) -> {out_path}")
            return
        if s == "failed":
            sys.exit(f"generation failed: {st.get('error')}")
    sys.exit(f"timed out after {timeout_s}s waiting for job {job_id}")


def cmd_decision(a) -> None:
    """Structured decision via SenseNova-Decision-4B (/v1/decisions)."""
    url = resolve_url(a.url)
    # English routing example from the upstream repo (examples/en/request.json).
    default_request = {
        "state": (
            "The parcel is intact and the barcode is readable. The destination on "
            "the order is Hangzhou. The shipping label says Suzhou."
        ),
        "questions": {
            "route": {
                "type": "choice",
                "instructions": (
                    "Repack a damaged parcel. For an intact parcel, send it for "
                    "manual review if the cities on the label and order differ. "
                    "Otherwise, sort it as usual. What should happen to this parcel?"
                ),
                "criteria": {
                    "sort": "Sort as usual",
                    "review": "Send for manual review",
                    "repack": "Repack the parcel",
                },
            }
        },
    }
    using_default = a.request is None
    if using_default:
        payload = default_request
    else:
        if a.request == "-":
            raw = sys.stdin.read()
        else:
            if not os.path.exists(a.request):
                sys.exit(f"request file not found: {a.request}")
            with open(a.request, encoding="utf-8") as f:
                raw = f.read()
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as e:
            sys.exit(f"invalid JSON request: {e}")
        if not isinstance(payload, dict):
            sys.exit("decision request must be a JSON object")

    headers = {"Content-Type": "application/json"}
    needs_image_header = "assets" in payload or any(
        isinstance(q, dict) and q.get("type") in ("box", "bbox")
        for q in (payload.get("questions") or {}).values()
    )
    if needs_image_header:
        headers["SenseNova-Danger-Zone-Images"] = "true"

    req = authed_request(
        f"{url}/v1/decisions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        res = json.loads(r.read().decode("utf-8"))

    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
            f.write("\n")
        print(f"{GREEN}saved response{RESET} to {a.out}", file=sys.stderr)

    print(json.dumps(res, ensure_ascii=False, indent=2))

    if using_default and not getattr(a, "no_check", False):
        choice = (((res.get("answers") or {}).get("route") or {}).get("choice"))
        if choice != "review":
            print(f"{RED}unexpected answer{RESET}: expected route.choice == 'review', "
                  f"got {choice!r}", file=sys.stderr)
            sys.exit(1)
        print(f"{GREEN}check ok{RESET}: route.choice == 'review'", file=sys.stderr)


def cmd_raw(a) -> None:
    """POST arbitrary JSON to an arbitrary path:  cluster.py raw /props '{}'"""
    url = resolve_url(a.url)
    req = authed_request(
        url + a.path,
        data=(a.body or "{}").encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        print(r.read().decode())


def cmd_repl(a) -> None:
    """Interactive multi-turn chat. Commands inside: /new /think /nothink /quit."""
    url = resolve_url(a.url)
    history: list = []
    think = not a.no_think
    print(f"{CYAN}saluki repl{RESET} @ {url}")
    print(f"{DIM}commands: /new  /think  /nothink  /quit{RESET}")
    while True:
        try:
            line = input(f"{CYAN}you>{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line == "/quit":
            break
        if line == "/new":
            history = []
            print(f"{DIM}history cleared{RESET}")
            continue
        if line == "/think":
            think = True
            print(f"{DIM}thinking on{RESET}")
            continue
        if line == "/nothink":
            think = False
            print(f"{DIM}thinking off{RESET}")
            continue

        payload = {
            "model": a.model,
            "messages": build_messages(a.system, line, history),
            "temperature": a.temperature,
            "top_p": a.top_p,
            "max_tokens": a.max_tokens,
            "stream": True,
            "cache_prompt": True,
        }
        if not think:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        sys.stdout.write(f"{GREEN}saluki>{RESET} ")
        answer = post_stream(url + "/v1/chat/completions", payload, show_reasoning=think)

        history.append({"role": "user", "content": line})
        history.append({"role": "assistant", "content": answer or "(no content)"})


def main() -> None:
    p = argparse.ArgumentParser(prog="cluster", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", help="override the tunnel URL")
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help="model id sent to the server (any value; llama-server ignores it)")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(sp, need_prompt=True):
        if need_prompt:
            sp.add_argument("prompt", help="the user message")
        else:
            sp.add_argument("prompt", nargs="?", default=None,
                            help="the user message (optional; a default is used)")
        sp.add_argument("--system", help="system prompt")
        sp.add_argument("--temperature", type=float, default=0.6)
        sp.add_argument("--top-p", type=float, default=0.95)
        sp.add_argument("--max-tokens", type=int, default=2048)
        sp.add_argument("--no-think", action="store_true",
                        help="disable the thinking phase (faster, better for tools)")

    sub.add_parser("health", help="server health").set_defaults(func=cmd_health)
    sub.add_parser("props", help="server properties / model info").set_defaults(func=cmd_props)
    sub.add_parser("models", help="list models").set_defaults(func=cmd_models)
    sub.add_parser("slots", help="show context slots").set_defaults(func=cmd_slots)
    sub.add_parser("reset", help="reset/restart llama-server remotely").set_defaults(func=cmd_reset)

    sp = sub.add_parser("chat", help="single-shot chat")
    add_common(sp)
    sp.set_defaults(func=cmd_chat)

    sp = sub.add_parser("stream", help="alias of chat (streams by default)")
    add_common(sp)
    sp.set_defaults(func=cmd_chat)

    sp = sub.add_parser("tools", help="demonstrate tool calling")
    add_common(sp, need_prompt=False)
    sp.set_defaults(func=cmd_tools)

    sp = sub.add_parser("repl", help="interactive multi-turn chat")
    add_common(sp, need_prompt=False)
    sp.set_defaults(func=cmd_repl)

    sp = sub.add_parser("tokenize", help="count tokens for a string")
    sp.add_argument("text")
    sp.set_defaults(func=cmd_tokenize)

    sp = sub.add_parser("decision", help="structured decision via SenseNova-Decision-4B (/v1/decisions)")
    sp.add_argument("request", nargs="?", default=None,
                    help="JSON request file, or '-' for stdin (default: built-in routing example)")
    sp.add_argument("--out", "-o", default=None, help="save response JSON to file")
    sp.add_argument("--no-check", action="store_true",
                    help="do not verify the built-in routing example answer")
    sp.set_defaults(func=cmd_decision)

    sp = sub.add_parser("raw", help="raw POST to a path")
    sp.add_argument("path")
    sp.add_argument("body", nargs="?", default="{}")
    sp.set_defaults(func=cmd_raw)

    sp = sub.add_parser("gen", help="generate image via /v1/images/generations")
    sp.add_argument("prompt", help="prompt text describing the image")
    sp.add_argument("--image", "-i", action="append", default=[],
                    help="reference input image file (can be specified multiple times)")
    sp.add_argument("--size", default="1024x1024", help="image size (e.g. 1024x1024, 768x768, 512x512)")
    sp.add_argument("--steps", default=None, help="inference steps")
    sp.add_argument("--seed", default=None, help="random seed (integer)")
    sp.add_argument("--guidance-scale", type=float, default=None, help="classifier-free guidance scale")
    sp.add_argument("--img-guidance-scale", type=float, default=None, help="image guidance scale")
    sp.add_argument("--max-input-image-size", type=int, default=512, help="max reference image dimension (default 512)")
    sp.add_argument("--offload-model", action="store_true", default=None, help="enable layer offload to save VRAM")
    sp.add_argument("--face-left", default=None, help="reference face image to swap onto the left/foreground person")
    sp.add_argument("--face-right", default=None, help="reference face image to swap onto the right/background person")
    sp.add_argument("--face", action="append", default=[], help="reference face image to swap onto detected faces")
    sp.add_argument("--out", "-o", default="output.png", help="output file path (default output.png)")
    sp.set_defaults(func=cmd_gen)

    sp = sub.add_parser("parse", help="parse document image with Nemotron OCR")
    sp.add_argument("image", help="path to document image (PNG, JPG, WebP)")
    sp.add_argument("--mode", choices=["markdown", "full", "chart"], default="markdown",
                    help="extraction mode: markdown (clean text/tables), full (bboxes+classes), or chart")
    sp.add_argument("--prompt", default="", help="optional custom control prompt")
    sp.add_argument("--max-tokens", type=int, default=4096, help="max output tokens (default 4096)")
    sp.add_argument("--raw", action="store_true", help="output raw tokens including bboxes and classes")
    sp.add_argument("--out", "-o", default=None, help="save parsed output to file")
    sp.set_defaults(func=cmd_parse)

    sp = sub.add_parser("docling", help="convert a page (image/PDF) to DocLang/Markdown via Granite-Docling-V2")
    sp.add_argument("image", help="page image (PNG/JPG/WebP) or a PDF")
    sp.add_argument("--page", type=int, default=0, help="PDF page index (0-based, default 0)")
    sp.add_argument("--prompt", default="<doclang>",
                    help="DocLang task prompt: '<doclang>' or e.g. '<doclang> [<table>, <formula>]'")
    sp.add_argument("--max-tokens", type=int, default=16384, help="max output tokens (default 16384)")
    sp.add_argument("--raw", action="store_true", help="print raw DocLang (do not convert to Markdown)")
    sp.add_argument("--out", "-o", default=None, help="save output to file")
    sp.set_defaults(func=cmd_docling)

    sp = sub.add_parser("tts", help="synthesize speech via Ming-3.0-TTS")
    sp.add_argument("text", help="text to synthesize into speech")
    sp.add_argument("--language", "-l", default="English",
                    choices=["English", "Chinese", "Cantonese", "Sichuanese", "Spanish", "French", "German", "Japanese", "Korean"],
                    help="language/dialect (default English)")
    sp.add_argument("--prompt-audio", help="reference audio file for voice cloning (WAV/MP3)")
    sp.add_argument("--prompt-text", help="reference audio transcript")
    sp.add_argument("--out", "-o", default="speech.wav", help="output WAV file (default speech.wav)")
    sp.set_defaults(func=cmd_tts)

    sp = sub.add_parser("video", help="image-to-video via SANA-WM (/v1/videos/generations)")
    sp.add_argument("prompt", help="text prompt describing the scene / motion")
    sp.add_argument("--image", "-i", required=True,
                    help="first-frame image (PNG/JPG/WebP)")
    sp.add_argument("--action", "-a", default=None,
                    help="WASD/IJKL action DSL, e.g. 'w-40,jw-24,w-40'")
    sp.add_argument("--camera", default=None,
                    help="(F,4,4) camera-to-world .npy (alternative to --action)")
    sp.add_argument("--intrinsics", default=None,
                    help=".npy intrinsics: (4,) = [fx,fy,cx,cy] or (3,3) K-matrix")
    sp.add_argument("--num-frames", type=int, default=81,
                    help="requested frames (snapped to 8k+1; default 81)")
    sp.add_argument("--fps", type=int, default=16, help="output frames per second")
    sp.add_argument("--steps", type=int, default=40, help="DiT sampling steps")
    sp.add_argument("--cfg-scale", type=float, default=5.0, help="guidance scale")
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--translation-speed", type=float, default=0.05,
                    help="per-frame WASD translation magnitude")
    sp.add_argument("--rotation-speed-deg", type=float, default=1.2,
                    help="per-frame IJKL rotation magnitude (degrees)")
    sp.add_argument("--overlay", action="store_true",
                    help="composite the WASD/joystick overlay onto the output")
    sp.add_argument("--out", "-o", default="sana_wm.mp4",
                    help="output mp4 path (default sana_wm.mp4)")
    sp.set_defaults(func=cmd_video)

    a = p.parse_args()
    if a.cmd == "tools" and not getattr(a, "prompt", None):
        a.prompt = "What is the weather in Paris and Tokyo?"
    try:
        a.func(a)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        print(f"{RED}HTTP {e.code}{RESET} {e.reason}\n{body}", file=sys.stderr)
        sys.exit(1)
    except urllib.error.URLError as e:
        print(f"{RED}cannot reach server{RESET}: {e.reason}\n"
              f"Is the Kaggle kernel still running? Try './ctr.sh url'.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()