#!/bin/bash
# Once "DONE <prev>" is in w5_status.txt and the GPU is free: a 30-step memory test of <name>; if it fails or its peak is
# above <max MiB>, use <fallback name> instead. Then the full fold-0 job (pod/w5_job.sh: train, score, sweep, test inference).
#
#   nohup bash pod/w5_after_smoke.sh <gpu> <prev> <name> <fallback> [max MiB] > runs/w5_gpu<gpu>_after.log 2>&1 &
GPU=$1; PREV=$2; NAME=$3; FALLBACK=$4; MAXMIB=${5:-23500}
ROOT="${POD_ROOT:-/workspace/hotosm}"
SNAP="$ROOT/runs/w5_code_after_gpu${GPU}_$$"
rm -rf "$SNAP"; mkdir -p "$SNAP"
cp -r "$ROOT/code/hotroad" "$ROOT/code/tools" "$ROOT/code/configs" "$ROOT/code/pod" "$SNAP/"
echo "waiting for DONE $PREV ($(date +%T))"
until grep -q "^DONE $PREV " "$ROOT/runs/w5_status.txt"; do sleep 30; done
until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU")" -ge 23000 ]; do sleep 30; done
export HOTROAD_DATA="$ROOT/data" HOTROAD_IMAGE_PACK="$ROOT/data/zindi/images_pack" OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
SM="$ROOT/runs/smoke_$NAME"; rm -rf "$SM"
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU"; sleep 2; done ) > "$SM.mem" &
MP=$!
( cd "$SNAP" && CUDA_VISIBLE_DEVICES=$GPU python3 tools/train.py --cfg "configs/w5/$NAME.yaml" --out "$SM" --workers 14 --max-steps 30 > "$SM.log" 2>&1 ); rc=$?
kill $MP
peak=$(sort -n "$SM.mem" | tail -1)
echo "smoke $NAME rc=$rc peak ${peak} MiB ($(date +%T))"
RUN=$NAME
if [ "$rc" != 0 ] || [ "${peak:-99999}" -gt "$MAXMIB" ]; then RUN=$FALLBACK; fi
echo "SMOKE $NAME rc=$rc peak=$peak -> run $RUN $(date +%T)" >> "$ROOT/runs/w5_status.txt"
echo "=== $RUN start $(date +%T) on GPU $GPU"
CODE="$SNAP" WORKERS="${WORKERS:-14}" bash "$SNAP/pod/w5_job.sh" "$GPU" "$RUN"
echo "=== $RUN end $(date +%T)"
