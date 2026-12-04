#!/bin/bash
# Start a w5_fold_job.sh run on one GPU once an earlier job has written "DONE <prev>" to w5_status.txt and the GPU has
# enough free memory. The code is frozen first (as in w5_queue.sh).
#
#   nohup bash pod/w5_after.sh <gpu> <min free MiB> <prev name> <name> > /workspace/hotosm/runs/w5_gpu<gpu>_after.log 2>&1 &
GPU=$1; NEED=$2; PREV=$3; NAME=$4
ROOT="${POD_ROOT:-/workspace/hotosm}"
SNAP="$ROOT/runs/w5_code_after_gpu${GPU}_$$"
rm -rf "$SNAP"; mkdir -p "$SNAP"
cp -r "$ROOT/code/hotroad" "$ROOT/code/tools" "$ROOT/code/configs" "$ROOT/code/pod" "$SNAP/"
echo "waiting for DONE $PREV ($(date +%T))"
until grep -q "^DONE $PREV " "$ROOT/runs/w5_status.txt"; do sleep 30; done
while true; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU")
  [ "$free" -ge "$NEED" ] && break
  sleep 30
done
CODE="$SNAP" WORKERS="${WORKERS:-14}" bash "$SNAP/pod/w5_fold_job.sh" "$GPU" "$NAME"
