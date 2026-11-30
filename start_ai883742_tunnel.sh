#!/usr/bin/env bash
# Start Cloudflare tunnel (ai.883742.xyz) + local proxy to Kaggle kernel
# Run this in a dedicated terminal/background to keep the custom domain working

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="$ROOT/.env"
PROJECT="$ROOT/diffusiongemma-26b-a4b"

# Load tunnel token from .env
TUNNEL_TOKEN=$(grep "^CLOUDFLARE_TUNNEL_TOKEN=" "$ENV_FILE" | cut -d'=' -f2- | tr -d '"')
if [[ -z "$TUNNEL_TOKEN" ]]; then
    echo "ERROR: CLOUDFLARE_TUNNEL_TOKEN not found in .env"
    exit 1
fi

export CLUSTER_PROJECT="$PROJECT"

echo "============================================"
echo "Starting ai.883742.xyz tunnel stack"
echo "============================================"
echo "Project: $PROJECT"
echo "Tunnel token: ${TUNNEL_TOKEN:0:20}..."
echo ""

# Function to cleanup on exit
cleanup() {
    echo ""
    echo "Shutting down..."
    [[ -n "$PROXY_PID" ]] && kill $PROXY_PID 2>/dev/null
    [[ -n "$TUNNEL_PID" ]] && kill $TUNNEL_PID 2>/dev/null
    wait 2>/dev/null
    echo "Done."
}
trap cleanup EXIT INT TERM

# Start local proxy (forwards localhost:8080 -> current Kaggle tunnel URL)
echo "[1/2] Starting local proxy on port 8080..."
cd "$ROOT"
CLUSTER_PROJECT="$PROJECT" python3 lib/tunnel_proxy.py &
PROXY_PID=$!
sleep 2

# Start cloudflared tunnel (forwards ai.883742.xyz -> localhost:8080)
echo "[2/2] Starting Cloudflare tunnel (cloudflared)..."
echo "    This connects ai.883742.xyz to your local proxy"
cloudflared tunnel run --token "$TUNNEL_TOKEN" &
TUNNEL_PID=$!

echo ""
echo "============================================"
echo "✅ Tunnel stack running!"
echo "============================================"
echo "  ai.883742.xyz  -->  cloudflared  -->  localhost:8080  -->  Kaggle tunnel"
echo ""
echo "  Local proxy PID:  $PROXY_PID"
echo "  Cloudflared PID:  $TUNNEL_PID"
echo ""
echo "  Test with:  curl https://ai.883742.xyz/health"
echo "  Stop with:  Ctrl+C"
echo "============================================"

# Wait for both processes
wait $PROXY_PID $TUNNEL_PID
