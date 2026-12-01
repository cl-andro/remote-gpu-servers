#!/usr/bin/env python3
"""Discover running model instances across all Kaggle accounts and build opencode config.

Usage: discover_instances.py <project> <cfg_file> <with_rea> <model_type> [--global]

When --global is passed, also writes the config to ~/.config/opencode/opencode.json
so opencode works from ANY directory, not just this project.
"""

import json
import os
import sys
import subprocess


def load_kernel_ctx(project_dir):
    """Read __CTX__ from a project's kernel_config.py. Returns int or None."""
    kc = os.path.join(project_dir, "kernel_config.py")
    if not os.path.exists(kc):
        return None
    try:
        # Use a fresh namespace to avoid import caching issues
        ns = {}
        with open(kc) as f:
            exec(f.read(), ns)
        cfg = ns.get("CFG", {})
        return int(cfg.get("__CTX__", "32768"))
    except Exception:
        return None


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = [a for a in sys.argv[1:] if a.startswith("--")]
    write_global = "--global" in flags

    if len(args) < 4:
        print("Usage: discover_instances.py <project> <cfg_file> <with_rea> <model_type> [--global]", file=sys.stderr)
        sys.exit(1)

    project = args[0]
    cfg_file = args[1]
    with_rea = args[2].lower() in ("true", "1", "yes")
    model_type = args[3]

    # Load root .env
    root_env = os.path.abspath(os.path.join(project, "..", ".env"))
    if os.path.exists(root_env):
        with open(root_env) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip("'\"")
                if k not in os.environ and v:
                    os.environ[k] = v

    sys.path.insert(0, project)
    import kernel_config as k
    CFG = k.CFG
    alias = CFG.get("__MODEL_ALIAS__", "model")
    name = CFG.get("__PROJECT_NAME__", alias)
    local_ctx = int(CFG.get("__CTX__", "32768"))

    # Get project name from kernel-metadata.json
    kernel_meta = os.path.join(project, "kernel-metadata.json")
    base_kernel_id = ""
    if os.path.exists(kernel_meta):
        with open(kernel_meta) as f:
            base_kernel_id = json.load(f).get("id", "").split("/")[-1].replace("-server", "")

    root_dir = os.path.abspath(os.path.join(project, ".."))

    # Build a set of all known kernel IDs for this model family
    known_kernel_ids = set()
    model_prefix = base_kernel_id.split("-uncensored")[0] if base_kernel_id else ""
    for d in os.listdir(root_dir):
        dpath = os.path.join(root_dir, d)
        if os.path.isdir(dpath):
            km = os.path.join(dpath, "kernel-metadata.json")
            if os.path.exists(km):
                try:
                    with open(km) as f:
                        kid = json.load(f).get("id", "")
                        if kid and model_prefix and model_prefix in kid:
                            known_kernel_ids.add(kid)
                except Exception:
                    pass

    if not known_kernel_ids and base_kernel_id:
        for user in ("zkmohammad", "ammarkhan91", "jkmohammad", "hatimkhan786"):
            known_kernel_ids.add(f"{user}/{base_kernel_id}-server")

    if "uncensored" in alias.lower():
        for user in ("zkmohammad", "ammarkhan91", "jkmohammad", "hatimkhan786"):
            known_kernel_ids.add(f"{user}/ternary-bonsai-2-5-27b-uncensored-server")

    account_tokens = [
        ("1", os.environ.get("KAGGLE_ACCOUNT_1_TOKEN")),
        ("2", os.environ.get("KAGGLE_ACCOUNT_2_TOKEN")),
        ("3", os.environ.get("KAGGLE_ACCOUNT_3_TOKEN")),
        ("4", os.environ.get("KAGGLE_ACCOUNT_4_TOKEN")),
    ]

    instances = []

    # Phase 1: Check Kaggle API for RUNNING kernels, then find matching url files
    for acc_num, token in account_tokens:
        if not token:
            continue
        os.environ["KAGGLE_API_TOKEN"] = token

        for kid in known_kernel_ids:
            if not kid:
                continue
            try:
                result = subprocess.run(
                    ["kaggle", "kernels", "status", kid],
                    capture_output=True, text=True, timeout=30
                )
                if "RUNNING" in result.stdout:
                    # Find the url file — check model-family projects only
                    url = None
                    src_project = None
                    # Build list of model-family projects (including current)
                    family_projects = [project]
                    for d in os.listdir(root_dir):
                        dpath = os.path.join(root_dir, d)
                        if not os.path.isdir(dpath) or dpath == os.path.abspath(project):
                            continue
                        km = os.path.join(dpath, "kernel-metadata.json")
                        if os.path.exists(km):
                            try:
                                with open(km) as f:
                                    kid2 = json.load(f).get("id", "")
                                if kid2 and model_prefix and model_prefix in kid2:
                                    family_projects.append(dpath)
                            except Exception:
                                pass
                    # Search family projects for url files matching this account
                    for dp in family_projects:
                        for f in (f"url{acc_num}.txt", "url.txt"):
                            uf = os.path.join(dp, f)
                            if os.path.exists(uf):
                                with open(uf) as fh:
                                    u = fh.read().strip()
                                if u:
                                    url = u
                                    src_project = dp
                                    break
                        if url:
                            break

                    if url:
                        # Read the ACTUAL ctx from the source project that owns this URL
                        inst_ctx = load_kernel_ctx(src_project) if src_project else None
                        if inst_ctx is None:
                            inst_ctx = local_ctx
                        instances.append({
                            "account": f"Account {acc_num}",
                            "url": url,
                            "alias": f"{alias}-acc{acc_num}",
                            "name": f"{name} (Account {acc_num})",
                            "ctx": inst_ctx,
                            "src_project": os.path.basename(src_project) if src_project else "?",
                        })
                        break  # one instance per account
            except Exception as e:
                print(f"Warning: Could not check kernel {kid} on account {acc_num}: {e}", file=sys.stderr)

    # Phase 2: If no API-found instances, fall back to scanning url files directly
    if not instances:
        # Current project url files
        for acc_num in range(1, 5):
            for f in (f"url{acc_num}.txt", "url.txt"):
                uf = os.path.join(project, f)
                if os.path.exists(uf):
                    with open(uf) as fh:
                        url = fh.read().strip()
                    if url:
                        instances.append({
                            "account": f"Account {acc_num}",
                            "url": url,
                            "alias": f"{alias}-acc{acc_num}",
                            "name": f"{name} (Account {acc_num})",
                            "ctx": local_ctx,
                            "src_project": os.path.basename(project),
                        })
                        break
            if instances:
                break

    # Phase 3: Scan sibling projects in the SAME model family for url files
    if not instances:
        for d in sorted(os.listdir(root_dir)):
            dpath = os.path.join(root_dir, d)
            if not os.path.isdir(dpath) or dpath == os.path.abspath(project):
                continue
            # Only consider projects whose kernel ID matches the model family
            km = os.path.join(dpath, "kernel-metadata.json")
            if not os.path.exists(km):
                continue
            try:
                with open(km) as f:
                    kid = json.load(f).get("id", "")
                if not kid or (model_prefix and model_prefix not in kid):
                    continue  # not in our model family
            except Exception:
                continue
            for acc_num in range(1, 5):
                for f in (f"url{acc_num}.txt", "url.txt"):
                    uf = os.path.join(dpath, f)
                    if os.path.exists(uf):
                        with open(uf) as fh:
                            url = fh.read().strip()
                        if url:
                            inst_ctx = load_kernel_ctx(dpath) or local_ctx
                            instances.append({
                                "account": f"Account {acc_num} (via {d})",
                                "url": url,
                                "alias": f"{alias}-acc{acc_num}",
                                "name": f"{name} (Account {acc_num} via {d})",
                                "ctx": inst_ctx,
                                "src_project": d,
                            })
                            break
                if instances:
                    break
            if instances:
                break

    if not instances:
        print("No running instances found. Start with: ./bin/cluster <model> up", file=sys.stderr)
        sys.exit(1)

    # ---- Build opencode config ----
    # Use the MAXIMUM ctx across all instances for compaction math (most headroom)
    max_ctx = max(inst["ctx"] for inst in instances)
    # Per-instance output and usable
    output_default = int(os.environ.get("CLUSTER_MAX_OUTPUT") or min(8192, max(2048, max_ctx // 4)))

    # Compaction settings — defaults chosen to avoid premature compaction:
    #   buffer 50% means compact only when half the context is still free
    #   auto=false can be forced via CLUSTER_AUTO_COMPACT=0
    auto_compact = os.environ.get("CLUSTER_AUTO_COMPACT", "1") != "0"
    buffer = os.environ.get("CLUSTER_COMPACT_BUFFER") or "50%"

    api_key = os.environ.get("CLUSTER_API_KEY") or os.environ.get("CLUSTER_AUTH_PASS") or ""

    providers = {}
    for inst in instances:
        inst_ctx = inst["ctx"]
        inst_output = int(os.environ.get("CLUSTER_MAX_OUTPUT") or min(8192, max(2048, inst_ctx // 4)))
        inst_usable = max(2048, inst_ctx - inst_output - 512)
        providers[f"cluster-{inst['alias']}"] = {
            "npm": "@ai-sdk/openai-compatible",
            "name": f"Cluster {inst['account']}",
            "options": {"baseURL": inst["url"].rstrip("/") + "/v1", "apiKey": api_key},
            "models": {
                inst["alias"]: {
                    "id": inst["alias"],
                    "name": inst["name"],
                    "limit": {"context": inst_usable, "output": inst_output},
                }
            },
        }

    default_alias = instances[0]["alias"]
    default_provider = f"cluster-{default_alias}"

    # Compaction keep: based on max usable context
    max_usable = max(2048, max_ctx - output_default - 512)
    keep = int(os.environ.get("CLUSTER_COMPACT_KEEP") or max(2000, min(15000, max_usable // 4)))

    cfg = {
        "$schema": "https://opencode.ai/config.json",
        "provider": providers,
        "model": f"{default_provider}/{default_alias}",
        "compaction": {
            "auto": auto_compact,
            "keep": {"tokens": keep},
            "buffer": buffer,
        },
    }

    # Background compaction only makes sense for large contexts; disable by default
    # to prevent the "compaction check on first message" issue
    if max_ctx > 65536 and os.environ.get("CLUSTER_BG_COMPACTION", "0") == "1":
        cfg["experimental"] = {"background_compaction": True}

    compact_model = os.environ.get("CLUSTER_COMPACT_MODEL")
    if compact_model:
        cfg.setdefault("agents", {})["compaction"] = {"model": compact_model}

    if not with_rea:
        cfg["mcp"] = {"rea": {"enabled": False}}

    # Write to primary cfg_file
    os.makedirs(os.path.dirname(os.path.abspath(cfg_file)), exist_ok=True)
    with open(cfg_file, "w") as f:
        json.dump(cfg, f, indent=2)

    # Write to project-local .cluster/opencode.json
    proj_cfg = os.path.join(project, ".cluster", "opencode.json")
    os.makedirs(os.path.dirname(proj_cfg), exist_ok=True)
    with open(proj_cfg, "w") as f:
        json.dump(cfg, f, indent=2)

    # Write to GLOBAL config so opencode works from any directory
    if write_global:
        global_cfg_dir = os.path.expanduser("~/.config/opencode")
        os.makedirs(global_cfg_dir, exist_ok=True)
        global_cfg = os.path.join(global_cfg_dir, "opencode.json")

        # MERGE instead of overwrite: the global config also holds the user's
        # own providers (e.g. the Dahl provider their agent runs on). A full
        # overwrite drops those, so e.g. "DeepSeek V4 Flash (Dahl)" flips to
        # "(unavailable)" the moment a cluster tunnel is (re)configured.
        existing = {}
        if os.path.exists(global_cfg):
            try:
                with open(global_cfg) as f:
                    existing = json.load(f)
            except Exception as e:
                print(f"  warn: could not read existing {global_cfg}: {e}", file=sys.stderr)
                existing = {}

        merged = cfg if not isinstance(existing, dict) else {}
        if isinstance(existing, dict):
            # Preserve every top-level key, then layer cluster settings on top.
            merged.update(existing)
            # Providers: drop stale cluster-* entries, keep everything else,
            # then apply the freshly discovered cluster instances.
            providers = {}
            for pk, pv in existing.get("provider", {}).items():
                if pk.startswith("cluster-"):
                    continue
                providers[pk] = pv
            for pk, pv in cfg.get("provider", {}).items():
                providers[pk] = pv
            merged["provider"] = providers
            # Cluster-tuned top-level settings.
            for k in ("compaction",):
                if k in cfg:
                    merged[k] = cfg[k]
            if "mcp" in cfg:
                merged.setdefault("mcp", {})
                if isinstance(merged["mcp"], dict):
                    merged["mcp"].update(cfg["mcp"])
                else:
                    merged["mcp"] = cfg["mcp"]
            # Default model: first cluster instance (the launched agent targets
            # the tunneled model); user can switch back to e.g. Dahl in-picker.
            if cfg.get("model"):
                merged["model"] = cfg["model"]

        with open(global_cfg, "w") as f:
            json.dump(merged, f, indent=2)
        kept = len(existing.get("provider", {}))
        print(f"  merged GLOBAL config (preserved {kept} existing provider(s)): {global_cfg}")

    print(f"wrote {cfg_file}")
    print(f"  Found {len(instances)} running instance(s):")
    for inst in instances:
        print(f"    - {inst['account']}: {inst['url']}  ctx={inst['ctx']} (src: {inst['src_project']})  model: {inst['alias']}")
    print(f"  Max context: {max_ctx}  |  buffer: {buffer}  |  auto-compact: {auto_compact}")
    print(f"  Default model: {default_provider}/{default_alias}")


if __name__ == "__main__":
    main()
