#!/usr/bin/env bash
# model-run.sh — Deploy qwen4-35b-a3b to Modal and run it
# Usage: ./model-run.sh [deploy|start|stop|logs|test|url]

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$PROJECT_DIR/.." && pwd)"
MODEL_NAME="qwen4-35b-a3b"
MODAL_APP="qwen4-35b-a3b"
VOLUME_NAME="qwen4-35b-a3b-models"
DEPLOY_SCRIPT="$REPO_ROOT/modal_qwen4_35b_a3b.py"
SERVICE_NAME="qwen4-35b-a3b-serve"

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

log_info() { echo -e "${BLUE}[INFO]${NC} $*"; }
log_ok() { echo -e "${GREEN}[OK]${NC} $*"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $*"; }
log_err() { echo -e "${RED}[ERR]${NC} $*"; }

check_modal() {
    if ! command -v modal &>/dev/null; then
        log_err "Modal CLI not found. Install: pip install modal && modal setup"
        exit 1
    fi
    if ! modal token info &>/dev/null; then
        log_err "Modal not authenticated. Run: modal setup"
        exit 1
    fi
}

get_endpoint() {
    modal app list 2>/dev/null | grep "$MODAL_APP" | awk '{print $NF}' | head -1
}

cmd="${1:-deploy}"

case "$cmd" in
    deploy)
        log_info "Deploying $MODEL_NAME to Modal..."
        check_modal

        # Ensure volume exists
        if ! modal volume list | grep -q "$VOLUME_NAME"; then
            log_info "Creating volume: $VOLUME_NAME"
            modal volume create "$VOLUME_NAME"
        fi

        # Pre-download models (idempotent)
        log_info "Pre-downloading models to volume..."
        modal run "$DEPLOY_SCRIPT::predownload_models"

        # Deploy
        log_info "Deploying app..."
        modal deploy "$DEPLOY_SCRIPT"

        # Get endpoint
        sleep 3
        ENDPOINT=$(get_endpoint)
        if [[ -n "$ENDPOINT" ]]; then
            log_ok "Deployed! Endpoint: $ENDPOINT"
            echo "$ENDPOINT" > "$PROJECT_DIR/modal_endpoint.txt"
        else
            log_warn "Deployed but couldn't fetch endpoint. Check: modal app list"
        fi
        ;;

    start)
        log_info "Starting $MODEL_NAME..."
        check_modal
        modal restart "$SERVICE_NAME" 2>/dev/null || modal deploy "$DEPLOY_SCRIPT"
        sleep 3
        ENDPOINT=$(get_endpoint)
        if [[ -n "$ENDPOINT" ]]; then
            echo "$ENDPOINT" > "$PROJECT_DIR/modal_endpoint.txt"
            log_ok "Started: $ENDPOINT"
        fi
        ;;

    stop)
        log_info "Stopping $MODEL_NAME (scales to zero, no cost)..."
        check_modal
        modal stop "$SERVICE_NAME" 2>/dev/null || true
        log_ok "Stopped"
        ;;

    logs)
        check_modal
        modal logs "$SERVICE_NAME" --follow
        ;;

    test)
        ENDPOINT="${2:-}"
        if [[ -z "$ENDPOINT" && -f "$PROJECT_DIR/modal_endpoint.txt" ]]; then
            ENDPOINT=$(cat "$PROJECT_DIR/modal_endpoint.txt")
        fi
        if [[ -z "$ENDPOINT" ]]; then
            ENDPOINT=$(get_endpoint)
        fi
        if [[ -z "$ENDPOINT" ]]; then
            log_err "No endpoint found. Deploy first or pass URL: ./model-run.sh test <url>"
            exit 1
        fi
        log_info "Testing $ENDPOINT..."
        python3 "$REPO_ROOT/lib/cluster.py" --url "$ENDPOINT" --model qwen4-35b-a3b health
        python3 "$REPO_ROOT/lib/cluster.py" --url "$ENDPOINT" --model qwen4-35b-a3b chat --no-think --max-tokens 100 "Reply with exactly: MODAL WORKING"
        ;;

    url)
        ENDPOINT=$(get_endpoint)
        if [[ -z "$ENDPOINT" && -f "$PROJECT_DIR/modal_endpoint.txt" ]]; then
            ENDPOINT=$(cat "$PROJECT_DIR/modal_endpoint.txt")
        fi
        if [[ -n "$ENDPOINT" ]]; then
            echo "$ENDPOINT"
        else
            log_err "No endpoint found. Deploy first."
            exit 1
        fi
        ;;

    status)
        check_modal
        modal app list | grep "$MODAL_APP" || echo "Not deployed"
        ;;

    *)
        echo "Usage: ./model-run.sh [deploy|start|stop|logs|test|url|status]"
        echo ""
        echo "Commands:"
        echo "  deploy  - Full deploy (create volume, download models, deploy)"
        echo "  start   - Restart/start the service"
        echo "  stop    - Scale to zero (no cost)"
        echo "  logs    - Follow live logs"
        echo "  test    - Run health + chat test"
        echo "  url     - Print the HTTPS endpoint"
        echo "  status  - Check deployment status"
        exit 1
        ;;
esac