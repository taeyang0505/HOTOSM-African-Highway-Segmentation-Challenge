#!/bin/bash
# Run wave-5 jobs one after another on one GPU, each once the GPU has enough free memory.
#
#   nohup bash pod/w5_queue.sh <gpu> <min free MiB> <name> [name...] > /workspace/hotosm/runs/w5_gpu<gpu>.log 2>&1 &
#
# The code is frozen first (a copy under runs/w5_code_gpu<gpu>), so syncing new code never disturbs a running queue.
GPU=$1; NEED=$2; shift 2
ROOT="${POD_ROOT:-/workspace/hotosm}"
SNAP="$ROOT/runs/w5_code_gpu${GPU}_$$"           # one snapshot per queue: a second queue must not delete the first one's working folder
rm -rf "$SNAP"; mkdir -p "$SNAP"
cp -r "$ROOT/code/hotroad" "$ROOT/code/tools" "$ROOT/code/configs" "$ROOT/code/pod" "$SNAP/"
for NAME in "$@"; do
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU")
    [ "$free" -ge "$NEED" ] && break
    sleep 30
  done
  echo "=== $NAME start $(date +%T) on GPU $GPU"
  CODE="$SNAP" WORKERS="${WORKERS:-14}" bash "$SNAP/pod/w5_job.sh" "$GPU" "$NAME"
  echo "=== $NAME end $(date +%T)"
done
echo "QUEUE DONE gpu $GPU $(date +%T)"
