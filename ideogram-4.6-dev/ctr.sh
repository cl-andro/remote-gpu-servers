#!/usr/bin/env bash
# Ideogram 4.6 Dev - ctr.sh wrapper
# Usage: ./ctr.sh push | up | url | status | logs | follow | test | bench | chat | stream | repl | tools | props | models | slots | tokenize | raw | stop | stop-url | output

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_NAME="$(basename "$PROJECT_DIR")"
LIB_DIR="$PROJECT_DIR/../lib"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

log_info() { echo -e "${BLUE}[INFO]${NC} $*"; }
log_ok() { echo -e "${GREEN}[OK]${NC} $*"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $*"; }
log_err() { echo -e "${RED}[ERR]${NC} $*"; }

# Load environment variables from .env if present
if [[ -f "$PROJECT_DIR/../.env" ]]; then
    set -a
    # shellcheck source=/dev/null
    source "$PROJECT_DIR/../.env"
    set +a
fi

# Default command
CMD="${1:-push}"
shift || true

case "$CMD" in
    push)
        log_info "Generating notebook.ipynb from kernel_config.py..."
        python3 "$LIB_DIR/make_kernel.py" "$PROJECT_DIR"
        log_info "Pushing notebook to Kaggle..."
        kaggle kernels push -p "$PROJECT_DIR" "$@"
        ;;
    up)
        "$0" push "$@"
        log_info "Waiting for tunnel URL..."
        "$0" url
        ;;
    url)
        log_info "Fetching tunnel URL from logs..."
        kaggle kernels output "$PROJECT_DIR" | grep -E "CONTROL_URL=|https://.*\.trycloudflare\.com" | head -1 | sed 's/.*\(https:\/\/.*\.trycloudflare\.com\).*/\1/' | tee "$PROJECT_DIR/url.txt"
        ;;
    status)
        kaggle kernels status "$PROJECT_DIR"
        ;;
    logs)
        kaggle kernels output "$PROJECT_DIR" | tail -100
        ;;
    follow)
        kaggle kernels output "$PROJECT_DIR" -f
        ;;
    test)
        URL=$("$0" url 2>/dev/null | tail -1)
        if [[ -z "$URL" ]]; then
            log_err "Could not get tunnel URL. Is the kernel running?"
            exit 1
        fi
        log_info "Testing health endpoint at $URL/health"
        curl -s "$URL/health" | jq . || curl -s "$URL/health"
        ;;
    bench)
        URL=$("$0" url 2>/dev/null | tail -1)
        if [[ -z "$URL" ]]; then
            log_err "Could not get tunnel URL. Is the kernel running?"
            exit 1
        fi
        log_info "Running benchmark at $URL/v1/images/generations"
        TIME_START=$(date +%s.%N)
        curl -s -X POST "$URL/v1/images/generations" \
            -H "Content-Type: application/json" \
            -d '{"prompt": "A beautiful sunset over mountains, photorealistic", "width": 1024, "height": 1024, "num_inference_steps": 28}' | jq .
        TIME_END=$(date +%s.%N)
        ELAPSED=$(echo "$TIME_END - $TIME_START" | bc)
        log_info "Request completed in ${ELAPSED}s"
        ;;
    chat|stream|repl|tools|props|models|slots|tokenize|raw)
        URL=$("$0" url 2>/dev/null | tail -1)
        if [[ -z "$URL" ]]; then
            log_err "Could not get tunnel URL. Is the kernel running?"
            exit 1
        fi
        python3 "$LIB_DIR/cluster.py" "$URL" "$CMD" "$@"
        ;;
    stop)
        log_info "Stopping kernel..."
        kaggle kernels stop "$PROJECT_DIR" "$@"
        ;;
    stop-url)
        if [[ -f "$PROJECT_DIR/stop_url.txt" ]]; then
            cat "$PROJECT_DIR/stop_url.txt"
        else
            log_warn "No stop_url.txt found. Run 'ctr.sh url' first."
        fi
        ;;
    output)
        kaggle kernels output "$PROJECT_DIR" -p "$PROJECT_DIR/output" "$@"
        ;;
    *)
        log_err "Unknown command: $CMD"
        echo "Usage: $0 {push|up|url|status|logs|follow|test|bench|chat|stream|repl|tools|props|models|slots|tokenize|raw|stop|stop-url|output}"
        exit 1
        ;;
esac