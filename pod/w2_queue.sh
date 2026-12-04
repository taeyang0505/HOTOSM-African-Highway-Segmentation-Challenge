#!/bin/bash
# Run wave-2 jobs one after another on one GPU, each once the GPU has enough free memory.
#
#   nohup bash pod/w2_queue.sh <gpu> <min free MiB> <name> [name...] > /workspace/hotosm/runs/w2_gpu<gpu>.log 2>&1 &
#
# The code is frozen first (a copy under runs/w2_code_gpu<gpu>), so syncing new code never disturbs a running queue.
GPU=$1; NEED=$2; shift 2
ROOT="${POD_ROOT:-/workspace/hotosm}"
SNAP="$ROOT/runs/w2_code_gpu$GPU"
rm -rf "$SNAP"; mkdir -p "$SNAP"
cp -r "$ROOT/code/hotroad" "$ROOT/code/tools" "$ROOT/code/configs" "$ROOT/code/pod" "$SNAP/"
for NAME in "$@"; do
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU")
    [ "$free" -ge "$NEED" ] && break
    sleep 30
  done
  echo "=== $NAME start $(date +%T) on GPU $GPU"
  CODE="$SNAP" WORKERS="${WORKERS:-8}" bash "$SNAP/pod/w2_job.sh" "$GPU" "$NAME"
  echo "=== $NAME end $(date +%T)"
done
echo "QUEUE DONE gpu $GPU $(date +%T)"
