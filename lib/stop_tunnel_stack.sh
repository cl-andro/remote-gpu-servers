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
