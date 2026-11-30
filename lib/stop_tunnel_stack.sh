#!/usr/bin/env bash
# Stop Cloudflare tunnel stack for a project
# Usage: stop_tunnel_stack.sh <project_dir>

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

# Stop cloudflared
if [[ -f "$PROJECT/cloudflared.pid" ]]; then
    PID=$(cat "$PROJECT/cloudflared.pid" 2>/dev/null)
    if [[ -n "$PID" ]] && kill -0 "$PID" 2>/dev/null; then
        kill "$PID" 2>/dev/null
        echo "[Tunnel Stack] Stopped cloudflared (PID: $PID)"
    fi
    rm -f "$PROJECT/cloudflared.pid"
fi

# Also kill by token pattern
if [[ -n "$TUNNEL_TOKEN" ]]; then
    pkill -f "cloudflared tunnel run.*$TUNNEL_TOKEN" 2>/dev/null || true
fi

# Stop proxy
if [[ -f "$PROJECT/tunnel_proxy.pid" ]]; then
    PID=$(cat "$PROJECT/tunnel_proxy.pid" 2>/dev/null)
    if [[ -n "$PID" ]] && kill -0 "$PID" 2>/dev/null; then
        kill "$PID" 2>/dev/null
        echo "[Tunnel Stack] Stopped proxy (PID: $PID)"
    fi
    rm -f "$PROJECT/tunnel_proxy.pid"
fi

# Also kill by project path
pkill -f "tunnel_proxy.py.*$PROJECT" 2>/dev/null || true

echo "[Tunnel Stack] Stopped"
