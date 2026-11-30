#!/usr/bin/env bash
# Stop Cloudflare tunnel stack for a project
# Usage: stop_tunnel_stack.sh <project_dir>
#
# Permanently clears zombies: kills by PID file AND by process match AND by
# port ownership. Guarantees port 8081 is released after stop.

set -euo pipefail

PROJECT="${1:-}"
if [[ -z "$PROJECT" || ! -d "$PROJECT" ]]; then
    echo "Usage: $0 <project_dir>"
    exit 1
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="$ROOT/.env"

TUNNEL_TOKEN=$(grep "^CLOUDFLARE_TUNNEL_TOKEN=" "$ENV_FILE" 2>/dev/null | cut -d'=' -f2- | tr -d '"')

echo "[Tunnel Stack] Stopping for $PROJECT..."

# 1. Stop cloudflared: by pid file
if [[ -f "$PROJECT/cloudflared.pid" ]]; then
    PID=$(cat "$PROJECT/cloudflared.pid" 2>/dev/null)
    if [[ -n "$PID" ]] && kill -0 "$PID" 2>/dev/null; then
        kill "$PID" 2>/dev/null && echo "[Tunnel Stack] Stopped cloudflared (PID: $PID)"
    fi
    rm -f "$PROJECT/cloudflared.pid"
fi
# by token match (covers stale/detached processes from earlier runs)
if [[ -n "$TUNNEL_TOKEN" ]]; then
    pkill -9 -f "cloudflared tunnel run.*$TUNNEL_TOKEN" 2>/dev/null || true
fi

# 2. Stop proxy: by pid file
if [[ -f "$PROJECT/tunnel_proxy.pid" ]]; then
    PID=$(cat "$PROJECT/tunnel_proxy.pid" 2>/dev/null)
    if [[ -n "$PID" ]] && kill -0 "$PID" 2>/dev/null; then
        kill "$PID" 2>/dev/null && echo "[Tunnel Stack] Stopped proxy (PID: $PID)"
    fi
    rm -f "$PROJECT/tunnel_proxy.pid"
fi
# by process match (covers ANY zombie copy, regardless of cwd/env)
pkill -9 -f "lib/tunnel_proxy.py" 2>/dev/null || true

# 3. Kill whatever still owns port 8081 (zombie guarantee)
sleep 2
OWNER=$(ss -tlnp 2>/dev/null | grep ":8081 " | grep -oE "pid=[0-9]+" | grep -oE "[0-9]+" | head -1)
if [[ -n "$OWNER" ]] && [[ "$OWNER" != "0" ]] && kill -0 "$OWNER" 2>/dev/null; then
    echo "[Tunnel Stack] Killing zombie holding :8081 (PID: $OWNER)"
    kill -9 "$OWNER" 2>/dev/null || true
    sleep 1
fi

if ss -tln 2>/dev/null | grep -q ":8081 "; then
    echo "[Tunnel Stack] WARNING: port 8081 still occupied"
else
    echo "[Tunnel Stack] Port 8081 released ✓"
fi
echo "[Tunnel Stack] Stopped"
