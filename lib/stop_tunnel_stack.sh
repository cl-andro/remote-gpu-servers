#!/usr/bin/env bash
# Stop Cloudflare tunnel stack for the multi-account cluster.
# Usage: stop_tunnel_stack.sh <project_dir>
#
# Stops cloudflared + ALL per-account proxies and guarantees ports 8081-8084
# are released (zombie-safe).

set -euo pipefail

PROJECT="${1:-}"
if [[ -z "$PROJECT" ]]; then
    PROJECT="$PWD"
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="$ROOT/.env"

TUNNEL_TOKEN=$(grep "^CLOUDFLARE_TUNNEL_TOKEN=" "$ENV_FILE" 2>/dev/null | cut -d'=' -f2- | tr -d '"')

# ---- Do not tear down the shared named tunnel while ANY account still has a
# live kernel. ctr.sh clears its own accN.url when that account stops, so if any
# accN.url remains, another account is still serving through this stack and
# killing cloudflared/proxies would break its ai{N}.883742.xyz (Cloudflare
# 1033/530) -- the exact "account 2 suddenly 502s" failure.
STATE_DIR="$ROOT/.tunnel_state"
live=0
for acc in 1 2 3 4; do
    if [[ -s "$STATE_DIR/acc${acc}.url" ]]; then
        live=1
        echo "[Tunnel Stack] acc${acc} still live ($(cat "$STATE_DIR/acc${acc}.url")) - keeping stack up"
    fi
done
if [[ "$live" == "1" ]]; then
    echo "[Tunnel Stack] Other accounts still running - NOT stopping the shared tunnel stack."
    exit 0
fi

echo "[Tunnel Stack] Stopping cluster tunnel stack..."

# 1. Stop cloudflared
if [[ -n "$TUNNEL_TOKEN" ]]; then
    pkill -9 -f "cloudflared tunnel run.*$TUNNEL_TOKEN" 2>/dev/null || true
fi
pkill -9 -f "cloudflared tunnel run" 2>/dev/null || true

# 2. Stop all per-account proxies
pkill -9 -f "lib/tunnel_proxy.py" 2>/dev/null || true

# 3. Kill whatever still owns ports 8081-8084 (zombie guarantee)
sleep 2
for port in 8081 8082 8083 8084; do
    OWNER=$(ss -tlnp 2>/dev/null | grep ":$port " | grep -oE "pid=[0-9]+" | grep -oE "[0-9]+" | head -1)
    if [[ -n "$OWNER" ]] && [[ "$OWNER" != "0" ]] && kill -0 "$OWNER" 2>/dev/null; then
        echo "[Tunnel Stack] Killing zombie holding :$port (PID: $OWNER)"
        kill -9 "$OWNER" 2>/dev/null || true
        sleep 1
    fi
done

for port in 8081 8082 8083 8084; do
    if ss -tln 2>/dev/null | grep -q ":$port "; then
        echo "[Tunnel Stack] WARNING: port $port still occupied"
    else
        echo "[Tunnel Stack] Port $port released ✓"
    fi
done
echo "[Tunnel Stack] Stopped"
