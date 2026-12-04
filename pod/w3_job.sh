#!/bin/bash
# One wave-3 job on the pod: train -> context inference on fold 0 -> leaderboard-style score -> threshold sweep.
#
#   bash pod/w3_job.sh <gpu> <name> [extra train args...]      # name = configs/w3/<name>.yaml
#
# Results: runs/w3_results.txt (one line per inference mode, post_ctx_v4) and runs/w3_sweep_<name>.txt
# (tools/eda_metric/candidates.py: thresholds 0.10 .. 0.50 - a model trained without Dice must not be judged at 0.40 only).
# Hiera / SAM encoders are also inferred with 256-px windows (stride 64), the size they were trained on, next to the 2x2-tile windows.
set -uo pipefail
GPU=$1; NAME=$2; shift 2
ROOT="${POD_ROOT:-/workspace/hotosm}"; CODE="${CODE:-$ROOT/code}"
export HOTROAD_DATA="$ROOT/data"
D="$HOTROAD_DATA"
PACKS="$D/zindi/images_pack"
[ -f "$D/external/_merged/images_pack.npy" ] && PACKS="$PACKS:$D/external/_merged/images_pack"
export HOTROAD_IMAGE_PACK="$PACKS"
export OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 CUDA_VISIBLE_DEVICES=$GPU
OUT="$ROOT/runs/w3_${NAME}_f0"
cd "$CODE"
if [ "${SKIP_TRAIN:-0}" = "1" ] && [ -f "$OUT/best.pt" ]; then
  echo "=== scoring only $(date +%T)" >> "$OUT.log"                   # SKIP_TRAIN=1: the model is there, redo inference + scoring
else
  python3 tools/train.py --cfg "configs/w3/$NAME.yaml" --out "$OUT" --workers "${WORKERS:-10}" "$@" > "$OUT.log" 2>&1 \
    || { echo "TRAIN FAILED $NAME $(date +%T)" >> "$ROOT/runs/w3_status.txt"; exit 1; }
fi
MODES="w2"
grep -q "dinov2\|vit_" "configs/w3/$NAME.yaml" && MODES="w1s64"
grep -q "hiera\|samvit" "configs/w3/$NAME.yaml" && MODES="w2 w1s64"
for M in $MODES; do
  if [ "$M" = "w1s64" ]; then ARGS="--window 1 --stride 64 --keep 64 --tta flip --batch-size 32"; else ARGS="--window 2 --keep 64 --tta flip --batch-size 16"; fi
  python3 tools/infer_stitch.py --ckpt "$OUT/best.pt" --data-dir "$D/zindi" --layout "$D/eda/layout.csv" --folds "$D/zindi/folds_spatial.csv" \
      --fold 0 $ARGS --out "$OUT/val_ctx_$M.npz" >> "$OUT.log" 2>&1
  python3 tools/lb_estimate.py --probs "$OUT/val_ctx_$M.npz" --post configs/post_ctx_v4.yaml --data-dir "$D/zindi" --layout "$D/eda/layout.csv" \
      --folds "$D/zindi/folds_spatial.csv" --profile lb --boot 20 --workers 8 2>/dev/null | grep "interior + city" \
      | sed "s/^/$NAME $M post_ctx_v4 /" >> "$ROOT/runs/w3_results.txt"
  python3 tools/eda_metric/candidates.py --probs "$OUT/val_ctx_$M.npz" --post configs/post_ctx_v4.yaml \
      --out "$OUT/sweep_$M.npz" --thr 0.10 0.15 0.20 0.25 0.30 0.3965 0.50 --min-len 47.0628 --workers 8 2>/dev/null \
      | grep "thr" | sed "s/^/$NAME $M /" >> "$ROOT/runs/w3_sweep_$NAME.txt"
done
echo "DONE $NAME $(date +%T)" >> "$ROOT/runs/w3_status.txt"
