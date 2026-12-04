#!/usr/bin/env bash
# Pull results from the pod into ~/대회_data/HOTOSM/runs/pod/ on this Mac.
#
#   export POD_HOST=203.0.113.7 POD_PORT=40123 [POD_KEY=~/.ssh/id_ed25519]
#   bash pod/fetch.sh                 # tables, per-run config / logs / scores, and the caches needed to re-score locally
#   bash pod/fetch.sh --no-caches     # tables, configs, logs and scores only (a few MB)
#   bash pod/fetch.sh --all-caches    # every val_*.npz (about 280 MB per run)
#   bash pod/fetch.sh --ckpt          # also best.pt / last.pt (120 MB to 800 MB each)
#   bash pod/fetch.sh --only w1_base_f0,w1_ctx512_f0     # only these run folders (the tables always come)
#
# Per run, always: config.yaml, log.jsonl, best_val.json, console.log, score_*.txt.
# Default caches: val_tta.npz (single-tile, 8 views) and val_ctxp_*.npz (context + presence), ~110 MB per run.
set -euo pipefail

: "${POD_HOST:?set POD_HOST}"
: "${POD_PORT:?set POD_PORT}"
POD_KEY="${POD_KEY:-$HOME/.ssh/id_ed25519}"
POD_ROOT="${POD_ROOT:-/workspace/hotosm}"
DATA="${HOTOSM_DATA:-$HOME/대회_data/HOTOSM}"
DEST="${POD_DEST:-$DATA/runs/pod}"
case "$POD_HOST" in *@*) TARGET="$POD_HOST" ;; *) TARGET="root@$POD_HOST" ;; esac
SSH_OPTS="-p $POD_PORT -i $POD_KEY -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30"
RSH="ssh $SSH_OPTS"
remote() { ssh $SSH_OPTS "$TARGET" "$@"; }

CACHES=default; CKPT=0; ONLY=""
while [ $# -gt 0 ]; do
  case "$1" in
    --no-caches) CACHES=none ;;
    --all-caches) CACHES=all ;;
    --ckpt) CKPT=1 ;;
    --only) ONLY="$2"; shift ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
  shift
done

NAMES="config.yaml log.jsonl best_val.json console.log score_*.txt"
[ "$CACHES" = "default" ] && NAMES="$NAMES val_tta.npz val_ctxp_*.npz"
[ "$CACHES" = "all" ] && NAMES="$NAMES val_*.npz"
[ "$CKPT" = "1" ] && NAMES="$NAMES best.pt last.pt"

set -f                                     # NAMES holds patterns for the pod: never expand them here
mkdir -p "$DEST"
T0=$(date +%s)
# the tables first: they are what one usually wants to read
for f in pod_results.md pod_results.jsonl pod_status.json queue.log prefetch.log; do
  remote "cat '$POD_ROOT/runs/$f' 2>/dev/null" > "$DEST/$f.tmp" && [ -s "$DEST/$f.tmp" ] && mv "$DEST/$f.tmp" "$DEST/$f" || rm -f "$DEST/$f.tmp"
done

if remote "command -v rsync >/dev/null 2>&1"; then
  ARGS=""
  if [ -n "$ONLY" ]; then
    for run in $(echo "$ONLY" | tr ',' ' '); do ARGS="$ARGS --include=/$run/"; done
    ARGS="$ARGS --exclude=/*/"
  else
    ARGS="$ARGS --include=*/"
  fi
  for n in $NAMES; do ARGS="$ARGS --include=$n"; done
  # shellcheck disable=SC2086
  rsync -az $ARGS --exclude='*' -e "$RSH" "$TARGET:$POD_ROOT/runs/" "$DEST/"
else
  FIND=""
  for n in $NAMES; do FIND="$FIND -o -name '$n'"; done
  FIND="\\( ${FIND# -o } \\)"
  SCOPE="."
  [ -n "$ONLY" ] && SCOPE="$(echo "$ONLY" | tr ',' ' ')"
  remote "cd '$POD_ROOT/runs' && find $SCOPE -type f $FIND -print0 | tar --null -T - -czf -" | tar -C "$DEST" -xzf -
fi
echo "fetched into $DEST in $(( $(date +%s) - T0 )) s"
if [ -f "$DEST/pod_results.md" ]; then echo; cat "$DEST/pod_results.md"; fi
