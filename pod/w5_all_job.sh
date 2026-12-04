#!/bin/bash
# All-data (fold -1) wave-5 job: train on every training tile -> context inference on the test tiles with last.pt.
# No fold-0 scoring (the model has seen fold 0). Mode as in w5_job.sh: w1s64 for plain ViTs trained on 256 px, else w2.
#
#   bash pod/w5_all_job.sh <gpu> <name>      # name = configs/w5/<name>.yaml with data.fold -1
set -uo pipefail
GPU=$1; NAME=$2; shift 2
ROOT="${POD_ROOT:-/workspace/hotosm}"; CODE="${CODE:-$ROOT/code}"
export HOTROAD_DATA="$ROOT/data"
D="$HOTROAD_DATA"
export HOTROAD_IMAGE_PACK="$D/zindi/images_pack"
export OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 CUDA_VISIBLE_DEVICES=$GPU
OUT="$ROOT/runs/w5_${NAME}"
CFG="configs/w5/$NAME.yaml"
cd "$CODE"
grep -q "^  fold: -1" "$CFG" || { echo "NOT ALL-DATA $NAME $(date +%T)" >> "$ROOT/runs/w5_status.txt"; exit 1; }
echo "=== $NAME start $(date +%T) on GPU $GPU"
python3 tools/train.py --cfg "$CFG" --out "$OUT" --workers "${WORKERS:-14}" "$@" > "$OUT.log" 2>&1 \
  || { echo "TRAIN FAILED $NAME $(date +%T)" >> "$ROOT/runs/w5_status.txt"; exit 1; }
[ -f "$OUT/last.pt" ] || { echo "NO last.pt $NAME $(date +%T)" >> "$ROOT/runs/w5_status.txt"; exit 1; }
if grep -qE "vit_|eva02_" "$CFG" && ! grep -q "^size: 512" "$CFG"; then
  ARGS="--window 1 --stride 64 --keep 64 --tta flip --batch-size 32"; M=w1s64
else
  ARGS="--window 2 --keep 64 --tta flip --batch-size 16"; M=w2
fi
python3 tools/infer_stitch.py --ckpt "$OUT/last.pt" --data-dir "$D/zindi" --csv Test.csv --layout "$D/eda/layout.csv" \
    $ARGS --out "$OUT/test_ctx_$M.npz" >> "$OUT.log" 2>&1 \
  && echo "TEST $NAME $M $(date +%T)" >> "$ROOT/runs/w5_status.txt" \
  || echo "TEST FAILED $NAME $(date +%T)" >> "$ROOT/runs/w5_status.txt"
echo "DONE $NAME $(date +%T)" >> "$ROOT/runs/w5_status.txt"
echo "=== $NAME end $(date +%T)"
