#!/usr/bin/env bash
# Verify ai.883742.xyz tunnel is working
# Reads credentials from .env (never hardcodes secrets)

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="$ROOT/.env"

# Load auth from .env
AUTH_USER=$(grep "^CLUSTER_AUTH_USER=" "$ENV_FILE" 2>/dev/null | cut -d'=' -f2- | tr -d '"')
AUTH_PASS=$(grep "^CLUSTER_AUTH_PASS=" "$ENV_FILE" 2>/dev/null | cut -d'=' -f2- | tr -d '"')

echo "============================================"
echo "Verifying ai.883742.xyz tunnel stack"
echo "============================================"

# 1. Check local proxy
echo -n "1. Local proxy (localhost:8081/health): "
code=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:8081/health 2>/dev/null || echo "000")
if [[ "$code" == "200" ]]; then
    echo "✅ $code"
else
    echo "❌ $code (start proxy first)"
fi

# 2. Check cloudflared process
echo -n "2. Cloudflared process: "
if pgrep -f "cloudflared tunnel" >/dev/null 2>&1; then
    echo "✅ Running"
else
    echo "❌ Not running"
fi

# 3. Check custom domain
echo -n "3. Custom domain (ai.883742.xyz/health): "
code=$(curl -s -o /dev/null -w "%{http_code}" https://ai.883742.xyz/health 2>/dev/null || echo "000")
if [[ "$code" == "200" ]]; then
    echo "✅ $code - FULLY WORKING!"
elif [[ "$code" == "404" ]]; then
    echo "❌ $code - Ingress rule missing in Cloudflare dashboard"
    echo "   → Go to: https://one.dash.cloudflare.com/"
    echo "   → Zero Trust → Networks → Tunnels"
    echo "   → Find tunnel: bc6f088d-ae8d-4fe7-a32d-27ca07aabe90"
    echo "   → Add ingress: ai.883742.xyz → http://localhost:8081"
else
    echo "❌ $code"
fi

# 4. Test chat endpoint
if [[ "$code" == "200" ]]; then
    echo -n "4. Chat test: "
    if [[ -n "$AUTH_USER" && -n "$AUTH_PASS" ]]; then
        resp=$(curl -s -u "$AUTH_USER:$AUTH_PASS" -X POST https://ai.883742.xyz/v1/chat/completions \
            -H "Content-Type: application/json" \
            -d '{"model":"diffusiongemma-26b-a4b","messages":[{"role":"user","content":"Hi"}],"max_tokens":10}' 2>/dev/null | head -c 200)
    else
        resp=$(curl -s -X POST https://ai.883742.xyz/v1/chat/completions \
            -H "Content-Type: application/json" \
            -d '{"model":"diffusiongemma-26b-a4b","messages":[{"role":"user","content":"Hi"}],"max_tokens":10}' 2>/dev/null | head -c 200)
    fi
    if echo "$resp" | grep -q "choices"; then
        echo "✅ Working"
    else
        echo "⚠️  Check response: $resp"
    fi
fi

echo "============================================"
