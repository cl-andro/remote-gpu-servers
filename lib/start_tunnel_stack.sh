#!/usr/bin/env bash
# Start Cloudflare tunnel stack for a project
# Usage: start_tunnel_stack.sh <project_dir>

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
    echo "No CLOUDFLARE_TUNNEL_TOKEN in .env - skipping tunnel stack"
    exit 0
fi

export CLUSTER_PROJECT="$PROJECT"

# Check if already running
if pgrep -f "cloudflared tunnel run.*$TUNNEL_TOKEN" >/dev/null 2>&1; then
    echo "Tunnel stack already running for this token"
    exit 0
fi

echo "[Tunnel Stack] Starting for $PROJECT..."

# Start local proxy (forwards localhost:8080 -> current Kaggle tunnel URL)
cd "$ROOT"
CLUSTER_PROJECT="$PROJECT" nohup python3 lib/tunnel_proxy.py > "$PROJECT/tunnel_proxy.log" 2>&1 &
PROXY_PID=$!
echo $PROXY_PID > "$PROJECT/tunnel_proxy.pid"
sleep 2

# Start cloudflared tunnel (forwards ai.883742.xyz -> localhost:8080)
nohup cloudflared tunnel run --token "$TUNNEL_TOKEN" > "$PROJECT/cloudflared.log" 2>&1 &
TUNNEL_PID=$!
echo $TUNNEL_PID > "$PROJECT/cloudflared.pid"

echo "[Tunnel Stack] Started (proxy PID: $PROXY_PID, tunnel PID: $TUNNEL_PID)"
echo "[Tunnel Stack] Custom domain: https://ai.883742.xyz"
