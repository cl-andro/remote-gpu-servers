#!/usr/bin/env bash
# global-run.sh — launch opencode with the Kaggle cluster model from ANY directory.
#
# Usage:
#   ./global-run.sh                          # use default model (ternary-bonsai-2.5-27b-uncensored)
#   ./global-run.sh <model-name>             # use a specific model project
#   ./global-run.sh <model-name> <dir>       # start opencode in a specific directory
#   ./global-run.sh <model-name> --with-rea  # include REA MCP tools
#
# This writes the opencode config to ~/.config/opencode/opencode.json (global)
# so opencode picks it up from any working directory.
#
# If the global config dir is not writable, sudo is requested.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODEL="${1:-ternary-bonsai-2.5-27b-uncensored}"
TARGET_DIR="${2:-$PWD}"
WITH_REA="false"
ARGS=()

# Parse args
shift 2>/dev/null || true
for arg in "$@"; do
  case "$arg" in
    --with-rea) WITH_REA="true" ;;
    -*) ARGS+=("$arg") ;;
    *) TARGET_DIR="$arg" ;;
  esac
done

# Validate model project exists
if [[ ! -f "$ROOT/$MODEL/kernel-metadata.json" ]]; then
  echo "global-run: unknown model '$MODEL'" >&2
  echo "available models:" >&2
  for d in "$ROOT"/*/; do
    [[ -f "$d/kernel-metadata.json" ]] && echo "  $(basename "$d")" >&2
  done
  exit 1
fi

PROJECT="$ROOT/$MODEL"
GLOBAL_CFG_DIR="$HOME/.config/opencode"
GLOBAL_CFG="$GLOBAL_CFG_DIR/opencode.json"

# Ensure global config dir is writable (ask for sudo if not)
if [[ ! -w "$GLOBAL_CFG_DIR" ]] && [[ ! -w "$HOME/.config" ]]; then
  echo "global-run: need to create $GLOBAL_CFG_DIR (requesting sudo)..."
  sudo mkdir -p "$GLOBAL_CFG_DIR"
  sudo chown -R "$(whoami):$(id -gn)" "$GLOBAL_CFG_DIR"
fi
mkdir -p "$GLOBAL_CFG_DIR"

# Load .env for Kaggle tokens
if [[ -f "$ROOT/.env" ]]; then
  while IFS= read -r line || [[ -n "$line" ]]; do
    [[ "$line" =~ ^[[:space:]]*# ]] && continue
    [[ "$line" =~ ^[[:space:]]*$ ]] && continue
    if [[ "$line" == *=* ]]; then
      key="${line%%=*}"
      val="${line#*=}"
      key="$(echo "$key" | tr -d '[:space:]')"
      val="$(echo "$val" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' -e 's/^"//' -e 's/"$//' -e "s/^'//" -e "s/'$//")"
      [[ -n "$key" ]] && export "$key"="$val"
    fi
  done < "$ROOT/.env"
fi

MODEL_TYPE=$(python3 "$ROOT/lib/get_model_type.py" "$PROJECT" 2>/dev/null || echo llm)

echo "=== global-run: model=$MODEL type=$MODEL_TYPE ==="
echo "  discovering running instances across all Kaggle accounts..."

# Discover instances and write configs (including global)
python3 "$ROOT/lib/discover_instances.py" "$PROJECT" "$ROOT/.opencode/opencode.json" "$WITH_REA" "$MODEL_TYPE" --global

echo
echo "  global config written to: $GLOBAL_CFG"
echo "  starting opencode in: $TARGET_DIR"
echo "  (Ctrl-C or /exit to quit — Kaggle sessions keep running)"
echo

cd "$TARGET_DIR"
opencode reload >/dev/null 2>&1 || true
opencode "${ARGS[@]}"
