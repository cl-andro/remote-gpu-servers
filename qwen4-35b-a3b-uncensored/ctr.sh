#!/usr/bin/env bash
# Thin wrapper: every project has one of these so you can `cd <project> && ./ctr.sh <cmd>`
# The real logic lives in ../lib/ctr.sh
set -euo pipefail
exec "$(dirname "$0")/../lib/ctr.sh" --project "$(cd "$(dirname "$0")" && pwd)" "$@"