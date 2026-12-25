#!/usr/bin/env python3
"""Discover ALL model projects across the cluster and build opencode config.

Usage: discover_instances.py <project> <cfg_file> <with_rea> <model_type> [--global]

New multi-account subdomain architecture:
    Account 1 (zkmohammad)  -> https://ai.883742.xyz  -> localhost:8081
    Account 2 (ammarkhan91) -> https://ai2.883742.xyz -> localhost:8082
    Account 3 (jkmohammad)  -> https://ai3.883742.xyz -> localhost:8083
    Account 4 (hatimkhan786)-> https://ai4.883742.xyz -> localhost:8084

EVERY chat-capable project in the repo is listed in opencode (running AND idle).
- A project's account is derived from the owner in its kernel-metadata.json.
- Running models are confirmed via .tunnel_state/acc{N}.kernel (published by
  lib/ctr.sh on `up`) plus an optional live Kaggle RUNNING check.
- Every model's baseURL = its ACCOUNT's stable subdomain (never stale):
  when the kernel restarts and the trycloudflare URL rotates, the local proxy
  behind the subdomain silently repoints. Idle models keep the same subdomain,
  so they start working the moment their kernel comes up.
"""

import json
import os
import sys
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Stable per-account subdomains (must match ~/.cloudflared/config.yml + proxy ports)
ACCOUNT_SUBDOMAINS = {
    1: "https://ai.883742.xyz",
    2: "https://ai2.883742.xyz",
    3: "https://ai3.883742.xyz",
    4: "https://ai4.883742.xyz",
}

# Modal deployment detection: projects with modal_endpoint.txt are considered "running"
# via Modal serverless (HTTPS endpoint, auto-scales to zero).

# Model types that have /v1/chat/completions and therefore make sense in opencode.
# Everything else (image gen, OCR, TTS, parser) is managed by its own CLI.
NON_CHAT_TYPES = {
    "flux", "flux-face", "sdxl", "diffusion", "sd-checkpoint", "omnigen",
    "janus", "zimage", "parse", "ming-tts", "ming", "unlimited-ocr-2",
    "xiaomi-ocr-0", "image", "tts", "edge0", "edge0-completion",
    "sana-wm", "sana_wm", "video", "world-model", "image-to-video",
    "docling", "granite-docling", "decision", "sensenova-decision",
}


def load_env(root_env: Path) -> None:
    if not root_env.exists():
        return
    for line in root_env.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip("'\"")
        if k not in os.environ and v:
            os.environ[k] = v


def load_account_usernames():
    """Return {account_index:int -> username:str} from .account_cache.json."""
    cache_file = ROOT / ".account_cache.json"
    if not cache_file.exists():
        return {}
    try:
        cache = json.loads(cache_file.read_text())
    except Exception:
        return {}
    out = {}
    for idx, data in cache.items():
        try:
            idx_i = int(idx)
        except (TypeError, ValueError):
            continue
        username = (data or {}).get("username")
        if username:
            out[idx_i] = username
    return out


def load_kernel_ctx(project_dir: Path):
    """Read __CTX__ from a project's kernel_config.py."""
    kc = project_dir / "kernel_config.py"
    if not kc.exists():
        return None
    try:
        ns = {}
        with open(kc) as f:
            exec(f.read(), ns)
        cfg = ns.get("CFG", {})
        return int(cfg.get("__CTX__", "32768"))
    except Exception:
        return None


def load_project_meta(project_dir: Path):
    """Load alias/name/ctx/model_type from a project's kernel_config.py."""
    kc = project_dir / "kernel_config.py"
    meta = {"alias": None, "name": None, "ctx": 32768, "type": "llm"}
    if not kc.exists():
        return meta
    try:
        ns = {}
        with open(kc) as f:
            exec(f.read(), ns)
        cfg = ns.get("CFG", {})
        meta["alias"] = cfg.get("__MODEL_ALIAS__", "").split(",")[0].strip()
        meta["name"] = cfg.get("__PROJECT_NAME__", meta["alias"] or project_dir.name)
        meta["ctx"] = int(cfg.get("__CTX__", "32768"))
        meta["type"] = cfg.get("__MODEL_TYPE__", "llm") or "llm"
    except Exception:
        pass
    if not meta["alias"]:
        meta["alias"] = project_dir.name
    return meta


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = [a for a in sys.argv[1:] if a.startswith("--")]
    write_global = "--global" in flags

    if len(args) < 4:
        print("Usage: discover_instances.py <project> <cfg_file> <with_rea> <model_type> [--global]", file=sys.stderr)
        sys.exit(1)

    primary_project = Path(args[0]).resolve()
    cfg_file = Path(args[1])
    with_rea = args[2].lower() in ("true", "1", "yes")
    _model_type_arg = args[3]

    # Load .env (tokens + auth)
    load_env(ROOT / ".env")
    api_key = os.environ.get("CLUSTER_API_KEY") or os.environ.get("CLUSTER_AUTH_PASS") or ""

    acc_usernames = load_account_usernames()
    username_to_acc = {u: i for i, u in acc_usernames.items()}
    # Well-known fallbacks mirroring .env
    username_to_acc.setdefault("zkmohammad", 1)
    username_to_acc.setdefault("ammarkhan91", 2)
    username_to_acc.setdefault("jkmohammad", 3)
    username_to_acc.setdefault("hatimkhan786", 4)

    account_tokens = {
        1: os.environ.get("KAGGLE_ACCOUNT_1_TOKEN") or "",
        2: os.environ.get("KAGGLE_ACCOUNT_2_TOKEN") or "",
        3: os.environ.get("KAGGLE_ACCOUNT_3_TOKEN") or "",
        4: os.environ.get("KAGGLE_ACCOUNT_4_TOKEN") or "",
    }

    # ---- Read .tunnel_state: account -> live kernel id + url ----
    state_dir = ROOT / ".tunnel_state"
    live_kernel = {}   # account -> kernel id currently live
    live_url = {}      # account -> current kernel URL
    for acc in range(1, 5):
        kf = state_dir / f"acc{acc}.kernel"
        uf = state_dir / f"acc{acc}.url"
        if kf.exists():
            live_kernel[acc] = kf.read_text().strip()
        if uf.exists():
            live_url[acc] = uf.read_text().strip()

    # ---- Enumerate ALL projects ----
    projects = []
    for d in sorted(ROOT.iterdir()):
        if not d.is_dir() or d.name.startswith(".") or d.name.startswith("__"):
            continue
        km = d / "kernel-metadata.json"
        if not km.exists():
            continue
        try:
            kid = json.loads(km.read_text()).get("id", "")
        except Exception:
            continue
        meta = load_project_meta(d)
        if meta["type"] in NON_CHAT_TYPES:
            continue
        # Account from kernel owner
        owner = (kid.split("/")[0] if "/" in kid else username_to_acc.get(d.name, "zkmohammad"))
        acc = username_to_acc.get(owner, 1)
        projects.append({
            "dir": d.name,
            "path": d,
            "kid": kid,
            "owner": owner,
            "acc": acc,
            "alias": meta["alias"],
            "name": meta["name"],
            "ctx": meta["ctx"],
            "type": meta["type"],
        })

    # ---- Determine running status ----
    # Primary: central state (authoritative for cluster-managed runs).
    # Optional: live Kaggle RUNNING check per account to confirm.
    do_status = os.environ.get("CLUSTER_SKIP_STATUS", "0") != "1"
    running_acc = {}  # account -> True/False

    for acc in range(1, 5):
        if acc in live_kernel:
            # Confirm still running via Kaggle (lightweight, one status call).
            # A manually-started interactive notebook may report CANCEL_ACKNOWLEDGED
            # for an old batch version even while its tunnel is healthy, so trust a
            # successful /health probe first.
            token = account_tokens.get(acc, "")
            confirmed = "confirmed"
            if live_url.get(acc):
                try:
                    import urllib.request
                    with urllib.request.urlopen(live_url[acc].rstrip("/") + "/health", timeout=5) as _r:
                        if _r.status == 200:
                            confirmed = "RUNNING"
                except Exception:
                    pass
            if confirmed != "RUNNING" and do_status and token and acc in live_kernel:
                os.environ["KAGGLE_API_TOKEN"] = token
                try:
                    r = subprocess.run(
                        ["kaggle", "kernels", "status", live_kernel[acc]],
                        capture_output=True, text=True, timeout=30,
                    )
                    confirmed = "RUNNING" if "RUNNING" in r.stdout else "stopped"
                except Exception:
                    confirmed = "confirmed"
            running_acc[acc] = (confirmed == "RUNNING" or confirmed == "confirmed")
        else:
            # Legacy fallback: a fresh url{N}.txt in some project dir
            found = False
            for p in projects:
                if p["acc"] != acc:
                    continue
                for f in (f"url{acc}.txt", "url.txt"):
                    uf = p["path"] / f
                    if uf.exists() and uf.read_text().strip():
                        live_url[acc] = uf.read_text().strip()
                        live_kernel[acc] = p["kid"]
                        found = True
                        break
                if found:
                    break
            running_acc[acc] = found

    # ---- Detect Modal deployments (modal_endpoint.txt in project dir) ----
    modal_endpoints = {}  # project_dir_name -> endpoint URL
    for p in projects:
        modal_file = p["path"] / "modal_endpoint.txt"
        if modal_file.exists():
            url = modal_file.read_text().strip()
            if url:
                modal_endpoints[p["dir"]] = url
                # Mark as running via Modal
                running_acc.setdefault(0, False)  # dummy acc 0 for Modal
                # We'll handle Modal separately in provider creation

    # ---- Build opencode providers: EVERY project, one provider each ----
    providers = {}
    running_instances = []
    idle_instances = []

    for p in projects:
        acc = p["acc"]
        subdomain = ACCOUNT_SUBDOMAINS.get(acc, "https://ai.883742.xyz")
        alias = p["alias"]
        
        # Check for Modal endpoint (takes precedence over Kaggle subdomain)
        modal_url = modal_endpoints.get(p["dir"])
        if modal_url:
            # Modal deployment: use direct HTTPS endpoint
            provider_key = f"modal-{p['dir']}"
            model_id = f"{alias}-modal"
            base_url = modal_url.rstrip('/') + "/v1"
            is_running = True
            model_name = f"{p['name']} · Modal (running)"
            running_instances.append({**p, "model_id": model_id, "provider": provider_key})
        else:
            # Kaggle cluster deployment
            provider_key = f"cluster-{p['dir']}-acc{acc}"
            model_id = f"{alias}-acc{acc}"
            base_url = f"{subdomain}/v1"
            is_running = running_acc.get(acc, False) and p["kid"] == live_kernel.get(acc, "")
            model_name = f"{p['name']} · Account {acc}"
            if is_running:
                model_name += " (running)"
                running_instances.append({**p, "model_id": model_id, "provider": provider_key})
            else:
                model_name += " (not running)"
                idle_instances.append({**p, "model_id": model_id, "provider": provider_key})

        usable = max(2048, p["ctx"] - max(2048, p["ctx"] // 4) - 512)
        output = max(2048, min(8192, p["ctx"] // 4))

        providers[provider_key] = {
            "npm": "@ai-sdk/openai-compatible",
            "name": f"{'Modal' if modal_url else 'Cluster'} {p['dir']} ({'Modal' if modal_url else f'Account {acc}'})",
            "options": {
                "baseURL": base_url,
                "apiKey": api_key,
            },
            "models": {
                model_id: {
                    "id": model_id,
                    "name": model_name,
                    "limit": {"context": usable, "output": output},
                }
            },
        }

    # ---- Default model: always use the primary (requested) project in the
    #      project-local config. For the global config (--global), prefer a
    #      running instance so the default works immediately.
    primary_meta = None
    for p in projects:
        if p["path"] == primary_project:
            primary_meta = p
            break

    default_model = None
    # Project config: always default to the requested project (even if idle).
    # Global config: prefer a running instance for immediate usability.
    is_global = write_global
    if primary_meta:
        # Check if primary project has Modal endpoint
        modal_url = modal_endpoints.get(primary_meta["dir"])
        if modal_url:
            default_model = f"modal-{primary_meta['dir']}/{primary_meta['alias']}-modal"
        else:
            default_model = f"cluster-{primary_meta['dir']}-acc{primary_meta['acc']}/{primary_meta['alias']}-acc{primary_meta['acc']}"
    elif running_instances:
        # Fallback: first running instance (global only; project case handled above)
        inst = running_instances[0]
        default_model = f"{inst['provider']}/{inst['model_id']}"

    # ---- Compaction tuning (based on largest project ctx) ----
    max_ctx = max((p["ctx"] for p in projects), default=32768)
    auto_compact = os.environ.get("CLUSTER_AUTO_COMPACT", "1") != "0"
    # buffer = share of the model's OWN window kept free before auto-compaction.
    # "15%" => compact once a session reaches 85% of that model's window
    # (each model has its own window, so one value scales per model). This is
    # opencode's own default. Override per-session with CLUSTER_COMPACT_BUFFER,
    # e.g. "10%" = compact at 90% full, "5%" = compact at 95% full.
    buffer = os.environ.get("CLUSTER_COMPACT_BUFFER") or "15%"
    keep = int(os.environ.get("CLUSTER_COMPACT_KEEP") or max(2000, min(15000, max_ctx // 4)))

    cfg = {
        "$schema": "https://opencode.ai/config.json",
        "provider": providers,
        "compaction": {
            "auto": auto_compact,
            "keep": {"tokens": keep},
            "buffer": buffer,
        },
    }
    if default_model:
        cfg["model"] = default_model

    if not with_rea:
        cfg["mcp"] = {"rea": {"enabled": False}}

    compact_model = os.environ.get("CLUSTER_COMPACT_MODEL")
    if compact_model:
        cfg.setdefault("agents", {})["compaction"] = {"model": compact_model}

    # ---- Write primary cfg_file ----
    cfg_file = cfg_file.resolve()
    os.makedirs(cfg_file.parent, exist_ok=True)
    with open(cfg_file, "w") as f:
        json.dump(cfg, f, indent=2)

    # ---- Write project-local .cluster/opencode.json ----
    proj_cfg = primary_project / ".cluster" / "opencode.json"
    os.makedirs(proj_cfg.parent, exist_ok=True)
    with open(proj_cfg, "w") as f:
        json.dump(cfg, f, indent=2)

    # ---- Write GLOBAL config (merge-preserving) ----
    if write_global:
        global_cfg_dir = Path.home() / ".config" / "opencode"
        global_cfg_dir.mkdir(parents=True, exist_ok=True)
        global_cfg = global_cfg_dir / "opencode.json"

        existing = {}
        if global_cfg.exists():
            try:
                existing = json.loads(global_cfg.read_text())
            except Exception as e:
                print(f"  warn: could not read existing {global_cfg}: {e}", file=sys.stderr)
                existing = {}

        merged = {}
        if isinstance(existing, dict):
            merged.update(existing)
            providers = {}
            for pk, pv in existing.get("provider", {}).items():
                if pk.startswith("cluster-"):
                    continue
                providers[pk] = pv
            for pk, pv in cfg.get("provider", {}).items():
                providers[pk] = pv
            merged["provider"] = providers
            for k in ("compaction",):
                if k in cfg:
                    merged[k] = cfg[k]
            if "mcp" in cfg:
                merged.setdefault("mcp", {})
                if isinstance(merged["mcp"], dict):
                    merged["mcp"].update(cfg["mcp"])
                else:
                    merged["mcp"] = cfg["mcp"]
            if cfg.get("model"):
                merged["model"] = cfg["model"]
        else:
            merged = cfg

        with open(global_cfg, "w") as f:
            json.dump(merged, f, indent=2)
        kept = len(existing.get("provider", {})) if isinstance(existing, dict) else 0
        print(f"  merged GLOBAL config (preserved {kept} existing provider(s)): {global_cfg}")

    # ---- Report ----
    print(f"wrote {cfg_file}")
    print(f"  {len(projects)} chat-capable project(s) listed (image/OCR/TTS excluded)")
    print(f"  Running: {len(running_instances)} | Idle: {len(idle_instances)}")
    for inst in running_instances:
        if 'modal' in inst.get('provider', ''):
            endpoint = modal_endpoints.get(inst['dir'], '?')
            print(f"    RUNNING  Modal      {inst['dir']:<30} {endpoint}  ctx={inst['ctx']}")
        else:
            print(f"    RUNNING  acc{inst['acc']} {inst['dir']:<30} {ACCOUNT_SUBDOMAINS.get(inst['acc'],'?')}  ctx={inst['ctx']}")
    for inst in idle_instances:
        if 'modal' in inst.get('provider', ''):
            endpoint = modal_endpoints.get(inst['dir'], '?')
            print(f"    idle     Modal      {inst['dir']:<30} {endpoint}  ctx={inst['ctx']}")
        else:
            print(f"    idle     acc{inst['acc']} {inst['dir']:<30} {ACCOUNT_SUBDOMAINS.get(inst['acc'],'?')}  ctx={inst['ctx']}")
    print(f"  Default model: {cfg.get('model', '(kept existing)')}")
    print(f"  buffer: {buffer}  auto-compact: {auto_compact}")


if __name__ == "__main__":
    main()
