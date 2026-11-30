#!/usr/bin/env bash
# Start Cloudflare tunnel stack for a project
# Usage: start_tunnel_stack.sh <project_dir>
#
# PERMANENT fix for "zombie port" problem:
# - checks BOTH cloudflared AND proxy; restarts whichever is dead
# - proxy/cloudflared are restarted independently, so a dead proxy can never
#   leave port 8081 occupied by a zombie-bound process while the script
#   claims "already running"

set -euo pipefail

PROJECT="${1:-}"
if [[ -z "$PROJECT" || ! -d "$PROJECT" ]]; then
    echo "Usage: $0 <project_dir>"
    exit 1
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="$ROOT/.env"

# Load tunnel token from .env
TUNNEL_TOKEN=$(grep "^CLOUDFLARE_TUNNEL_TOKEN=" "$ENV_FILE" 2>/dev/null | cut -d'=' -f2- | tr -d '"')
if [[ -z "$TUNNEL_TOKEN" ]]; then
    echo "[Tunnel Stack] No CLOUDFLARE_TUNNEL_TOKEN in .env - skipping tunnel stack"
    exit 0
fi

export CLUSTER_PROJECT="$PROJECT"
rm -f "$PROJECT/tunnel_proxy.pid" "$PROJECT/cloudflared.pid" 2>/dev/null || true

# ---- helper: is proxy alive AND actually bound to its port? ----
proxy_alive() {
    local pid
    pid=$(pgrep -f "lib/tunnel_proxy.py" 2>/dev/null | head -1)
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
        # confirm it is actually listening (not a zombie holding the port)
        if ss -tln 2>/dev/null | grep -q ":8081 "; then
            return 0
        fi
    fi
    return 1
}

# ---- helper: is cloudflared alive? ----
cf_alive() {
    pgrep -f "cloudflared tunnel run.*" >/dev/null 2>&1
}

# ===================== PROXY =====================
if proxy_alive; then
    echo "[Tunnel Stack] Proxy already healthy on :8081"
else
    # Kill any stale/zombie proxy before starting (releases the port)
    pkill -9 -f "lib/tunnel_proxy.py" 2>/dev/null || true
    sleep 2
    # Safety: if something else grabbed 8081, free it
    if ss -tln 2>/dev/null | grep -q ":8081 "; then
        echo "[Tunnel Stack] Port 8081 occupied by unknown process - not starting proxy"
        echo "[Tunnel Stack] Stale processes:"
        ss -tlnp 2>/dev/null | grep ":8081 " || true
        exit 1
    fi

    echo "[Tunnel Stack] Starting proxy (-> current tunnel URL from url.txt)..."
    cd "$ROOT"
    setsid nohup python3 -u lib/tunnel_proxy.py > "$PROJECT/tunnel_proxy.log" 2>&1 < /dev/null &
    echo $! > "$PROJECT/tunnel_proxy.pid"
    sleep 4
    if proxy_alive; then
        echo "[Tunnel Stack] Proxy UP on :8081"
    else
        echo "[Tunnel Stack] ERROR: proxy failed to start! Log tail:"
        tail -10 "$PROJECT/tunnel_proxy.log" 2>/dev/null || true
        exit 1
    fi
fi

# ===================== CLOUDFLARED =====================
if cf_alive; then
    echo "[Tunnel Stack] Cloudflared already running"
else
    echo "[Tunnel Stack] Starting cloudflared (ai.883742.xyz -> localhost:8081)..."
    setsid nohup cloudflared tunnel run --token "$TUNNEL_TOKEN" > "$PROJECT/cloudflared.log" 2>&1 < /dev/null &
    echo $! > "$PROJECT/cloudflared.pid"
    sleep 5
    if cf_alive; then
        echo "[Tunnel Stack] Cloudflared UP"
    else
        echo "[Tunnel Stack] ERROR: cloudflared failed to start! Log tail:"
        tail -10 "$PROJECT/cloudflared.log" 2>/dev/null || true
    fi
fi

echo "[Tunnel Stack] Custom domain: https://ai.883742.xyz"
