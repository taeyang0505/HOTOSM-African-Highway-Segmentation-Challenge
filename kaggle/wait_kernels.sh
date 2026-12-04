#!/bin/bash
# Wait until any of the given Kaggle kernels stops running, then print every status and exit.
#   bash kaggle/wait_kernels.sh hotroad-r1-folds hotroad-r2-f0
OWNER="${KAGGLE_OWNER:-hongtaeyang}"
INTERVAL="${INTERVAL:-120}"
while true; do
  done_any=0
  report=""
  for slug in "$@"; do
    status="$(kaggle kernels status "$OWNER/$slug" 2>&1 | tail -1)"
    report+="$status"$'\n'
    case "$status" in
      *RUNNING*|*QUEUED*) ;;
      *COMPLETE*|*ERROR*|*CANCEL*) done_any=1 ;;
      *) ;;                                   # network error or an unknown answer: ask again next round
    esac
  done
  if [ "$done_any" = 1 ]; then
    date
    printf '%s' "$report"
    exit 0
  fi
  sleep "$INTERVAL"
done
