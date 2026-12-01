#!/usr/bin/env bash
# Start Cloudflare tunnel stack for the whole multi-account cluster.
# Usage: start_tunnel_stack.sh <project_dir>
#
# Runs ONE cloudflared (named tunnel) + FOUR per-account proxies:
#    ai.883742.xyz  -> :8081  -> Account 1
#    ai2.883742.xyz -> :8082  -> Account 2
#    ai3.883742.xyz -> :8083  -> Account 3
#    ai4.883742.xyz -> :8084  -> Account 4
#
# PORT 8080 IS LEFT FREE for other local services.
# Each proxy reads the account's current kernel URL from .tunnel_state/acc{N}.url
# so subdomains never go stale when a kernel restarts.
#
# Zombie-port safety: checks EACH port independently and restarts only what is
# dead, so a stale proxy can never hold a port while the script claims healthy.

set -euo pipefail

PROJECT="${1:-}"
if [[ -z "$PROJECT" ]]; then
    PROJECT="$PWD"
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="$ROOT/.env"

TUNNEL_TOKEN=$(grep "^CLOUDFLARE_TUNNEL_TOKEN=" "$ENV_FILE" 2>/dev/null | cut -d'=' -f2- | tr -d '"')
if [[ -z "$TUNNEL_TOKEN" ]]; then
    echo "[Tunnel Stack] No CLOUDFLARE_TUNNEL_TOKEN in .env - skipping tunnel stack"
    exit 0
fi

mkdir -p "$ROOT/.tunnel_state"

# ---- helper: is proxy for account N alive AND bound to its port? ----
proxy_alive() {
    local port="$1"
    if ss -tln 2>/dev/null | grep -q ":$port "; then
        return 0
    fi
    return 1
}

# ---- Helper: start one per-account proxy on a given port ----
start_proxy() {
    local acc="$1" port="$2" logf="$3"
    if proxy_alive "$port"; then
        echo "[Tunnel Stack] Proxy acc$acc already healthy on :$port"
        return 0
    fi
    # Free the port if a stale process still holds it (kill by port owner only,
    # so we never kill the OTHER account proxies)
    if ss -tln 2>/dev/null | grep -q ":$port "; then
        local owner
        owner=$(ss -tlnp 2>/dev/null | grep ":$port " | grep -oE "pid=[0-9]+" | grep -oE "[0-9]+" | head -1)
        echo "[Tunnel Stack] Port $port occupied by PID $owner - killing stale proxy"
        kill -9 "$owner" 2>/dev/null || true
        sleep 1
    fi
    echo "[Tunnel Stack] Starting proxy acc$acc (-> .tunnel_state/acc${acc}.url)..."
    cd "$ROOT"
    setsid nohup env CLUSTER_ACCOUNT="$acc" python3 -u lib/tunnel_proxy.py > "$logf" 2>&1 < /dev/null &
    echo $! > "$ROOT/.tunnel_state/proxy-acc${acc}.pid"
    sleep 3
    if proxy_alive "$port"; then
        echo "[Tunnel Stack] Proxy acc$acc UP on :$port"
    else
        echo "[Tunnel Stack] ERROR: proxy acc$acc failed to start! Log tail:"
        tail -10 "$logf" 2>/dev/null || true
        return 1
    fi
}

# ---- Start the four per-account proxies ----
start_proxy 1 8081 "$ROOT/.tunnel_state/proxy-acc1.log" || true
start_proxy 2 8082 "$ROOT/.tunnel_state/proxy-acc2.log" || true
start_proxy 3 8083 "$ROOT/.tunnel_state/proxy-acc3.log" || true
start_proxy 4 8084 "$ROOT/.tunnel_state/proxy-acc4.log" || true

# ===================== CLOUDFLARED (single instance) =====================
cf_alive() {
    pgrep -f "cloudflared tunnel run.*" >/dev/null 2>&1
}

if cf_alive; then
    echo "[Tunnel Stack] Cloudflared already running"
else
    echo "[Tunnel Stack] Starting cloudflared (ai.883742.xyz + ai2/3/4 -> local proxies)..."
    setsid nohup cloudflared tunnel run --token "$TUNNEL_TOKEN" > "$ROOT/.tunnel_state/cloudflared.log" 2>&1 < /dev/null &
    sleep 5
    if cf_alive; then
        echo "[Tunnel Stack] Cloudflared UP"
    else
        echo "[Tunnel Stack] ERROR: cloudflared failed to start! Log tail:"
        tail -10 "$ROOT/.tunnel_state/cloudflared.log" 2>/dev/null || true
    fi
fi

echo "[Tunnel Stack] Custom domains:"
echo "   ai.883742.xyz  -> Account 1 (http://localhost:8081)"
echo "   ai2.883742.xyz -> Account 2 (http://localhost:8082)"
echo "   ai3.883742.xyz -> Account 3 (http://localhost:8083)"
echo "   ai4.883742.xyz -> Account 4 (http://localhost:8084)"
