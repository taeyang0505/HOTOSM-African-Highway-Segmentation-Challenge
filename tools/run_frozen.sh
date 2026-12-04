#!/bin/bash
# Start a long local run from a frozen copy of the code.
#
#   bash tools/run_frozen.sh <run-dir> <script under tools/> [script args...]
#   bash tools/run_frozen.sh ~/대회_data/HOTOSM/runs/r1m_cnxt_f0 train.py --cfg configs/r1m_cnxt.yaml
#
# Why: on macOS the evaluation worker processes are spawned and import the package from disk again.
# Editing hotroad/ while a run is going therefore mixes old objects with new code and the run dies
# (it happened on 2026-12-01). The copy in <run-dir>/code also records exactly what produced the run.
# Arguments that name a file under configs/ are redirected to the frozen copy.
set -euo pipefail
RUN="$1"; SCRIPT="$2"; shift 2
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-/opt/homebrew/Caskroom/mambaforge/base/bin/python3}"
SNAP="$RUN/code"
rm -rf "$SNAP"; mkdir -p "$SNAP"
rsync -a --exclude '__pycache__' "$ROOT/hotroad" "$ROOT/tools" "$ROOT/configs" "$SNAP"/
ARGS=()
for a in "$@"; do
  case "$a" in
    configs/*) ARGS+=("$SNAP/$a") ;;
    *) ARGS+=("$a") ;;
  esac
done
nohup "$PY" -I "$SNAP/tools/$SCRIPT" "${ARGS[@]}" > "$RUN.log" 2>&1 &
echo "started pid $! (log: $RUN.log, code: $SNAP)"
