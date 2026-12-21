#!/usr/bin/env bash
# lib/ctr.sh — generic lifecycle driver for remote-GPU inference projects.
#
# It is invoked by a thin per-project wrapper that passes --project <dir>:
#
#     ./saluki/ctr.sh push
#
#   push      regenerate notebook.ipynb and push it to Kaggle, starting the run
#   up        push (unless a session is already live) then wait for the URL
#   url       fetch the public tunnel URL from the live run logs -> url.txt
#   status    kernel run status
#   logs      print the log so far
#   follow    live-tail the kernel logs (Ctrl-C to detach)
#   stop      ask the kernel to exit, then wait for COMPLETE
#   stop-url  print/cache the stop URL for the current run
#   output    download the run's output files
#   test      health check + a sample chat through the tunnel
#   bench     measure prefill/decode tok/s (server timings + log checks)
#
# `push`/`up` refuse to push while the kernel is already QUEUED or RUNNING,
# because a push cancels that session and loses its queue slot. Pass --force
# (or FORCE_PUSH=1) to replace the live session anyway.
#
# The Kaggle token is read from <repo-root>/.env (KGAT_...).
set -euo pipefail

PROJECT=""
FORCE_PUSH="${FORCE_PUSH:-0}"
REMAINING=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --project) PROJECT="$2"; shift 2 ;;
    --force)   FORCE_PUSH=1; shift ;;
    *)         REMAINING+=("$1"); shift ;;
  esac
done
set -- ${REMAINING[@]+"${REMAINING[@]}"}

if [[ -z "$PROJECT" ]]; then
  echo "usage: ctr.sh --project <dir> <command>" >&2
  exit 2
fi
PROJECT="$(cd "$PROJECT" && pwd)"
CMD="${1:-}"
ROOT="$(cd "$PROJECT/.." && pwd)"
ENV_FILE="$ROOT/.env"
export CLUSTER_PROJECT="$PROJECT"

KERNEL="$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["id"])' \
          "$PROJECT/kernel-metadata.json")"
MODEL_ALIAS="$(python3 -c 'import sys;sys.path.insert(0,sys.argv[1]);import kernel_config as k;print(k.CFG.get("__MODEL_ALIAS__","model"))' \
          "$PROJECT" 2>/dev/null || echo model)"
MODEL_TYPE="$(python3 -c 'import sys;sys.path.insert(0,sys.argv[1]);import kernel_config as k;print(k.CFG.get("__MODEL_TYPE__","llm"))' \
          "$PROJECT" 2>/dev/null || echo llm)"
CLIENT="$ROOT/lib/cluster.py"

# Account-specific URL files (supports multi-account pool)
ACTIVE_ACCOUNT_IDX="$(cat "$ROOT/.active_account" 2>/dev/null || echo 1)"
URL_FILE_ACCOUNT="$PROJECT/url${ACTIVE_ACCOUNT_IDX}.txt"
STOP_URL_FILE_ACCOUNT="$PROJECT/stop_url${ACTIVE_ACCOUNT_IDX}.txt"
# Central per-account state (read by lib/tunnel_proxy.py per subdomain)
ACCOUNT_STATE_DIR="$ROOT/.tunnel_state"
mkdir -p "$ACCOUNT_STATE_DIR"
ACCOUNT_STATE_URL="$ACCOUNT_STATE_DIR/acc${ACTIVE_ACCOUNT_IDX}.url"
ACCOUNT_STATE_KERNEL="$ACCOUNT_STATE_DIR/acc${ACTIVE_ACCOUNT_IDX}.kernel"
# Fall back to legacy files for backwards compatibility
URL_FILE_LEGACY="$PROJECT/url.txt"
STOP_URL_FILE_LEGACY="$PROJECT/stop_url.txt"

# Use account-specific file if it exists, otherwise fall back to legacy
if [[ -f "$URL_FILE_ACCOUNT" ]]; then
    URL_FILE="$URL_FILE_ACCOUNT"
else
    URL_FILE="$URL_FILE_LEGACY"
fi
if [[ -f "$STOP_URL_FILE_ACCOUNT" ]]; then
    STOP_URL_FILE="$STOP_URL_FILE_ACCOUNT"
else
    STOP_URL_FILE="$STOP_URL_FILE_LEGACY"
fi

if [[ -f "$ENV_FILE" ]]; then
  while IFS= read -r line || [[ -n "$line" ]]; do
    [[ "$line" =~ ^[[:space:]]*# ]] && continue
    [[ "$line" =~ ^[[:space:]]*$ ]] && continue
    if [[ "$line" == *=* ]]; then
      key="${line%%=*}"
      val="${line#*=}"
      key="$(echo "$key" | tr -d '[:space:]')"
      val="$(echo "$val" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' -e 's/^"//' -e 's/"$//' -e "s/^'//" -e "s/'$//")"
      if [[ -n "$key" ]]; then
        export "$key"="$val"
      fi
    fi
  done < "$ENV_FILE"
  TOKEN=""
  if [[ -n "${ACTIVE_ACCOUNT_IDX:-1}" ]]; then
    TVAR="KAGGLE_ACCOUNT_${ACTIVE_ACCOUNT_IDX}_TOKEN"
    TOKEN="${!TVAR:-}"
  fi
  [[ -n "$TOKEN" ]] && export KAGGLE_API_TOKEN="$TOKEN"
fi

pretty() {
  # `kaggle kernels logs` emits JSON events; forward their `data` fields and
  # pass plain text through unchanged.
  python3 -c '
import sys, json
for raw in sys.stdin:
    line = raw.rstrip("\n").lstrip(",")
    if not line.lstrip().startswith("{"):
        sys.stdout.write(raw)
        continue
    try:
        rec = json.loads(line)
    except Exception:
        sys.stdout.write(raw)
        continue
    items = rec if isinstance(rec, list) else [rec]
    for r in items:
        if isinstance(r, dict) and "data" in r:
            sys.stdout.write(r.get("data", ""))
        else:
            sys.stdout.write(json.dumps(r) + "\n")
'
}

# The non-follow log call returns nothing while a run is live, so scrapers
# attach to the follow stream (which replays from the start) then detach.
kernel_log_text() {
  local target="$1"
  timeout "${SCRAPE_SECONDS:-25}" kaggle kernels logs -f "$target" 2>/dev/null | pretty || true
}

# Pull CONTROL_URL out of the log stream and cache it locally.
extract_url() {
  local target="$1" out marker
  out="$(kernel_log_text "$target")"
  marker="$(printf '%s\n' "$out" \
    | grep -oE 'CONTROL_URL=https://[a-zA-Z0-9.-]+' \
    | tail -1 | sed 's/^CONTROL_URL=//')"
  if [[ -n "$marker" ]]; then echo "$marker"; return 0; fi
  printf '%s\n' "$out" \
    | grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' \
    | tail -1
}

# Persist the live URL both in the project file and the central per-account
# state that the subdomain proxies (8081-8084) read.
publish_url() {
  local url="$1"
  echo "$url" | tee "$URL_FILE"
  printf '%s' "$url" > "$ACCOUNT_STATE_URL"
  printf '%s' "$KERNEL" > "$ACCOUNT_STATE_KERNEL"
}

# Pull the full STOP_URL (control tunnel + secret path) out of the logs.
extract_stop_url() {
  local target="$1"
  kernel_log_text "$target" \
    | grep -oE 'STOP_URL=https://[a-z0-9-]+\.trycloudflare\.com/stop/[0-9a-f]+' \
    | tail -1 \
    | sed 's/^STOP_URL=//'
}

# The slug a push would create: the *active account* decides the owner (see
# lib/account_pool.py), not the id currently stored in kernel-metadata.json.
active_slug() {
  local user title
  user="$(python3 "$ROOT/lib/account_pool.py" env 2>/dev/null \
          | sed -n "s/^export ACTIVE_ACCOUNT_USER='\(.*\)'$/\1/p")"
  title="$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["title"])' \
          "$PROJECT/kernel-metadata.json" 2>/dev/null || basename "$PROJECT")"
  if [[ -n "$user" ]]; then printf '%s/%s' "$user" "$title"; else printf '%s' "$KERNEL"; fi
}

# KernelWorkerStatus of a slug as one upper-case word (QUEUED/RUNNING/...), or
# empty when Kaggle does not answer.
session_state() {
  local target="$1"
  timeout "${STATUS_SECONDS:-45}" kaggle kernels status "$target" 2>/dev/null \
    | tail -1 \
    | grep -oE 'KernelWorkerStatus\.[A-Z_]+' \
    | sed 's/^KernelWorkerStatus\.//' || true
}

# Kaggle runs ONE session per kernel: pushing again cancels the session that is
# already queued/running and starts a new version at the back of the queue.
# This version of queue_guard no longer blocks - instead, 'up' will auto-stop
# any existing session before pushing a new one.
queue_guard() {
  # Disabled - we now handle auto-stop in 'up' command
  return 0
}

# Stop any existing session for this kernel (used by 'up' to replace live sessions)
stop_existing_session() {
  local state
  state="$(session_state "$KERNEL")"
  case "$state" in
    QUEUED|PENDING|STARTING|RUNNING)
      echo "Stopping existing $state session for $KERNEL ..."
      # Try to stop gracefully via control tunnel first
      STOP_URL="$(extract_stop_url "$KERNEL" || true)"
      if [[ -n "$STOP_URL" ]]; then
        python3 - "$STOP_URL" <<'PY' || true
import sys, urllib.request
try:
    with urllib.request.urlopen(sys.argv[1], timeout=30) as r:
        print(r.read().decode().strip() or f"HTTP {r.status}")
except Exception as e:
    print("stop request:", e)
PY
      fi
      # Wait for kernel to reach terminal state
      for _ in $(seq 1 30); do
        state="$(kaggle kernels status "$KERNEL" 2>/dev/null | tail -1 || true)"
        case "$state" in
          *COMPLETE*|*ERROR*|*CANCEL*)
            echo "Previous session stopped: $state"
            rm -f "$ACCOUNT_STATE_URL" "$ACCOUNT_STATE_KERNEL" 2>/dev/null || true
            return 0
            ;;
        esac
        sleep 5
      done
      echo "Warning: previous session may still be stopping, proceeding anyway..." >&2
      ;;
  esac
}

# Regenerate + push + start, clearing the cached tunnel files.
push_kernel() {
  local title
  python3 "$ROOT/lib/make_kernel.py" "$PROJECT"
  title="$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["title"])' "$PROJECT/kernel-metadata.json" 2>/dev/null || basename "$PROJECT")"
  python3 "$ROOT/lib/account_pool.py" push "$PROJECT" "$title"
  rm -f "$URL_FILE" "$STOP_URL_FILE"
}

case "$CMD" in
  push)
    queue_guard push || { echo "nothing pushed. Add --force to replace the live session." >&2; exit 1; }
    push_kernel
    ;;
  up)
    # Auto-stop any existing session before pushing new version
    stop_existing_session
    push_kernel
    PUSHED=1
    URL=""
    if [[ "$PUSHED" == "0" && -s "$URL_FILE" ]]; then
      URL="$(cat "$URL_FILE")"
      echo "using the tunnel URL already on file: $URL"
    else
      echo "waiting for the tunnel URL (first run downloads the model) ..."
    fi
    BAD_RUNS=0
    LAST_STATE=""
    for i in $(seq 1 "${UP_WAIT_TRIES:-90}"); do
      [[ -n "$URL" ]] && break
      URL="$(extract_url "$KERNEL" || true)"
      [[ -n "$URL" ]] && break

      # Check if kernel failed or was cancelled on Kaggle (ignore transitional CANCEL_ACKNOWLEDGED).
      # Kaggle keeps reporting the PREVIOUS run's outcome for a short while after a new
      # version is pushed, so require the failure state to repeat before giving up.
      K_STATUS="$(kaggle kernels status "$KERNEL" 2>/dev/null | tail -1 || true)"
      K_STATE="$(printf '%s' "$K_STATUS" | grep -oE 'KernelWorkerStatus\.[A-Z_]+' | sed 's/^KernelWorkerStatus\.//' || true)"
      if [[ -n "$K_STATE" && "$K_STATE" != "$LAST_STATE" ]]; then
        printf '  [%s] %s\n' "$(date -u +%H:%M:%SZ)" "$K_STATE" >&2
        LAST_STATE="$K_STATE"
      fi
      if [[ "$K_STATE" == "QUEUED" && "$i" == "5" ]]; then
        cat >&2 <<'EOF'
  still QUEUED: Kaggle's T4 x2 pool is congested (a batch session can wait hours).
  Leave it alone - do NOT run `up`/`push` again, that cancels it. Watch with
  `status`; `logs`/`follow` may return HTTP 500, which is Kaggle-side too.
EOF
      fi
      if [[ "$K_STATUS" =~ [Ee][Rr][Rr][Oo][Rr] || "$K_STATUS" =~ \.CANCELL?ED ]]; then
        BAD_RUNS=$((BAD_RUNS + 1))
        if (( BAD_RUNS >= 3 )); then
          echo -e "\nKernel failed on Kaggle: $K_STATUS" >&2
          echo "Showing error from kernel log:" >&2
          kaggle kernels output "$KERNEL" 2>/dev/null | tail -n 30 >&2 || true
          exit 1
        fi
      else
        BAD_RUNS=0
      fi

      sleep "${UP_POLL_SECONDS:-20}"
    done
    if [[ -z "$URL" ]]; then
      echo "no tunnel URL yet; keep watching with ./bin/cluster <project> follow" >&2
      exit 1
    fi
    publish_url "$URL"
    # Auto-start tunnel stack if Cloudflare token configured
    if grep -q "^CLOUDFLARE_TUNNEL_TOKEN=" "$ROOT/.env" 2>/dev/null; then
        echo "Starting Cloudflare tunnel stack for custom domain..."
        "$ROOT/lib/start_tunnel_stack.sh" "$PROJECT"
    fi
    ;;
  url)
    URL=""
    RETRIES="${URL_RETRIES:-3}"
    for i in $(seq 1 "$RETRIES"); do
      URL="$(extract_url "$KERNEL" || true)"
      [[ -n "$URL" ]] && break
      if [[ "$i" -lt "$RETRIES" ]]; then
        sleep "${URL_POLL_SECONDS:-5}"
      fi
    done
    if [[ -z "$URL" && -s "$URL_FILE" ]]; then
      URL="$(cat "$URL_FILE")"
      echo "(log stream unavailable - reusing $URL_FILE)" >&2
    fi
    if [[ -z "$URL" ]]; then
      echo "no tunnel URL yet. Check status with: ./bin/cluster $(basename "$PROJECT") status" >&2
      echo "or watch startup with:             ./bin/cluster $(basename "$PROJECT") follow" >&2
      echo "(an HTTP 500 from 'kernels logs' is a Kaggle outage, not a local error)" >&2
      exit 1
    fi
    publish_url "$URL"
    ;;
  status)
    kaggle kernels status "$KERNEL" 2>/dev/null | tail -1
    ;;
  logs)
    timeout "${LOGS_SECONDS:-20}" kaggle kernels logs -f "$KERNEL" 2>/dev/null | pretty || true
    ;;
  follow)
    kaggle kernels logs -f "$KERNEL" 2>/dev/null | pretty
    ;;
  stop)
    STOPPED="false"
    URL="$(cat "$URL_FILE" 2>/dev/null || true)"
    if [[ -n "$URL" ]]; then
      echo "Requesting shutdown via main tunnel $URL/stop ..."
      if python3 "$CLIENT" --url "$URL" --model "$MODEL_ALIAS" raw /stop '{}' 2>/dev/null; then
        STOPPED="true"
      fi
    fi
    if [[ "$STOPPED" != "true" ]]; then
      STOP_URL="$(cat "$STOP_URL_FILE" 2>/dev/null || true)"
      if [[ -z "$STOP_URL" ]]; then
        STOP_URL="$(extract_stop_url "$KERNEL" || true)"
        [[ -n "$STOP_URL" ]] && echo "$STOP_URL" > "$STOP_URL_FILE"
      fi
      if [[ -n "$STOP_URL" ]]; then
        echo "Requesting shutdown via control tunnel $STOP_URL ..."
        python3 - "$STOP_URL" <<'PY' || true
import sys, urllib.request
try:
    with urllib.request.urlopen(sys.argv[1], timeout=60) as r:
        print(r.read().decode().strip() or f"HTTP {r.status}")
except Exception as e:
    print("stop request via control tunnel:", e)
PY
      fi
    fi
    echo "Waiting for the kernel to stop (this can take a few minutes) ..."
    STATE=""
    for _ in $(seq 1 "${STOP_WAIT_TRIES:-40}"); do
      STATE="$(kaggle kernels status "$KERNEL" 2>/dev/null | tail -1 || true)"
      case "$STATE" in
        *COMPLETE*|*ERROR*|*CANCEL*)
          echo "Stopped: $STATE"
          echo "GPU released."
          # Clear central account state (kernel no longer live)
          rm -f "$ACCOUNT_STATE_URL" "$ACCOUNT_STATE_KERNEL" 2>/dev/null || true
          # Stop tunnel stack if running
          if grep -q "^CLOUDFLARE_TUNNEL_TOKEN=" "$ROOT/.env" 2>/dev/null; then
              "$ROOT/lib/stop_tunnel_stack.sh" "$PROJECT"
          fi
          exit 0
          ;;
      esac
      sleep "${STOP_POLL_SECONDS:-15}"
    done
    echo "Still showing: $STATE" >&2
    echo "It usually finishes shortly; re-check with: ./bin/cluster $(basename "$PROJECT") status" >&2
    ;;
  stop-url)
    STOP_URL="$(extract_stop_url "$KERNEL" || true)"
    if [[ -z "$STOP_URL" ]]; then
      echo "(no STOP_URL yet - run is not live)" >&2
      exit 1
    fi
    echo "$STOP_URL" | tee "$STOP_URL_FILE"
    ;;
  output)
    ( cd "$PROJECT" && kaggle kernels output "$KERNEL" -p ./output )
    ;;
  test)
    URL="$(cat "$URL_FILE" 2>/dev/null || extract_url "$KERNEL" || true)"
    [[ -z "$URL" ]] && { echo "no URL; run ./bin/cluster $(basename "$PROJECT") url first" >&2; exit 1; }
    echo "== health =="
    python3 "$CLIENT" --url "$URL" --model "$MODEL_ALIAS" health
    if [[ "$MODEL_TYPE" == "flux" || "$MODEL_TYPE" == "flux-face" || "$MODEL_TYPE" == "sdxl" || "$MODEL_TYPE" == "omnigen" || "$MODEL_TYPE" == "janus" || "$MODEL_TYPE" == "zimage" || "$MODEL_TYPE" == "sd-checkpoint" ]]; then
      echo "== test image generation (512x512) =="
      python3 "$CLIENT" --url "$URL" --model "$MODEL_ALIAS" gen \
        "a golden metallic robot in a futuristic desert, sharp focus, 8k" \
        --size 512x512 \
        --out "$PROJECT/test_output.png"
    elif [[ "$MODEL_TYPE" == "sana-wm" || "$MODEL_TYPE" == "sana_wm" || "$MODEL_TYPE" == "video" || "$MODEL_TYPE" == "world-model" || "$MODEL_TYPE" == "image-to-video" ]]; then
      echo "== test video server health =="
      python3 "$CLIENT" --url "$URL" --model "$MODEL_ALIAS" health
    elif [[ "$MODEL_TYPE" == "docling" || "$MODEL_TYPE" == "granite-docling" ]]; then
      echo "== test docling server (health + models) =="
      python3 "$CLIENT" --url "$URL" --model "$MODEL_ALIAS" health
      python3 "$CLIENT" --url "$URL" --model "$MODEL_ALIAS" models
    elif [[ "$MODEL_TYPE" == "parse" || "$MODEL_TYPE" == "nemotron-parse" ]]; then
      echo "== test parse server =="
      python3 "$CLIENT" --url "$URL" --model "$MODEL_ALIAS" chat --no-think --max-tokens 128 \
        "Reply with exactly: CLUSTER ONLINE"
    elif [[ "$MODEL_TYPE" == "ming-tts" || "$MODEL_TYPE" == "tts" || "$MODEL_TYPE" == "ming" ]]; then
      echo "== test tts server =="
      python3 "$CLIENT" --url "$URL" --model "$MODEL_ALIAS" chat --no-think --max-tokens 128 \
        "Reply with exactly: CLUSTER ONLINE"
    else
      echo "== chat (no reasoning) =="
      python3 "$CLIENT" --url "$URL" --model "$MODEL_ALIAS" chat --no-think --max-tokens 128 \
        "Reply with exactly: CLUSTER ONLINE"
    fi
    ;;
  bench)
    # Prompt/decode throughput measurement (server-side timings + log checks).
    URL="$(cat "$URL_FILE" 2>/dev/null || extract_url "$KERNEL" || true)"
    [[ -z "$URL" ]] && { echo "no URL; run ./bin/cluster $(basename "$PROJECT") url first" >&2; exit 1; }
    shift
    exec python3 "$ROOT/lib/bench.py" --url "$URL" "$@"
    ;;
  chat|stream|repl|tools|health|props|models|slots|reset|tokenize|raw|gen|parse|docling|tts|video)
    # Direct passthrough to the stdlib client (one-shot chat, REPL, image gen, etc.).
    # `$@` already begins with the command name.
    URL="$(cat "$URL_FILE" 2>/dev/null || extract_url "$KERNEL" || true)"
    [[ -z "$URL" ]] && { echo "no URL; run ./bin/cluster $(basename "$PROJECT") url first" >&2; exit 1; }
    exec python3 "$CLIENT" --url "$URL" --model "$MODEL_ALIAS" "$@"
    ;;
  *)
    sed -n '2,20p' "$0"
    exit 2
    ;;
esac