#!/bin/bash
# One wave-2 job on the pod: train -> context inference on the validation fold -> leaderboard-style score.
#
#   bash pod/w2_job.sh <gpu> <name> [extra train args...]      # name = configs/w2/<name>.yaml
#
# Results: one line per checkpoint and post-processing in /workspace/hotosm/runs/w2_results.txt
#          (same columns as tools/lb_estimate.py: tiles, score, line F1 (P/R), APLS, TOPO (P/R)).
# A model with a junction channel is also scored with side twigs at its predicted junctions (post_ctx_v4_j30/50/70).
# W2_CKPTS="best" scores only the best checkpoint (default: best and last).
set -uo pipefail
GPU=$1; NAME=$2; shift 2
ROOT="${POD_ROOT:-/workspace/hotosm}"; CODE="${CODE:-$ROOT/code}"
export HOTROAD_DATA="$ROOT/data"
D="$HOTROAD_DATA"
export HOTROAD_IMAGE_PACK="$D/zindi/images_pack:$D/external/_merged/images_pack"
export OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 CUDA_VISIBLE_DEVICES=$GPU
OUT="$ROOT/runs/w2_${NAME}_f0"
cd "$CODE"
python3 tools/train.py --cfg "configs/w2/$NAME.yaml" --out "$OUT" --workers "${WORKERS:-10}" "$@" > "$OUT.log" 2>&1 \
  || { echo "TRAIN FAILED $NAME $(date +%T)" >> "$ROOT/runs/w2_status.txt"; exit 1; }
VIT=0
grep -q "dinov2\|samvit\|vit_" "configs/w2/$NAME.yaml" && VIT=1          # ViTs: 256-px windows, as they were trained
for W in ${W2_CKPTS:-best last}; do
  [ -f "$OUT/$W.pt" ] || continue
  if [ "$VIT" = "1" ]; then
    python3 tools/infer_stitch.py --ckpt "$OUT/$W.pt" --data-dir "$D/zindi" --layout "$D/eda/layout.csv" --folds "$D/zindi/folds_spatial.csv" \
        --fold 0 --window 1 --stride 64 --keep 64 --tta flip --batch-size 32 --out "$OUT/val_ctx_$W.npz" >> "$OUT.log" 2>&1
  else
    python3 tools/infer_stitch.py --ckpt "$OUT/$W.pt" --data-dir "$D/zindi" --layout "$D/eda/layout.csv" --folds "$D/zindi/folds_spatial.csv" \
        --fold 0 --window 2 --keep 64 --tta flip --batch-size 16 --out "$OUT/val_ctx_$W.npz" >> "$OUT.log" 2>&1
  fi
  POSTS="post_ctx_v4"
  grep -q "kind: junction" "configs/w2/$NAME.yaml" && POSTS="post_ctx_v4 post_ctx_v4_j30 post_ctx_v4_j50 post_ctx_v4_j70"
  for P in $POSTS; do
    python3 tools/lb_estimate.py --probs "$OUT/val_ctx_$W.npz" --post "configs/$P.yaml" --data-dir "$D/zindi" --layout "$D/eda/layout.csv" \
        --folds "$D/zindi/folds_spatial.csv" --profile lb --boot 20 --workers 8 2>/dev/null | grep "interior + city" \
        | sed "s/^/$NAME $W $P /" >> "$ROOT/runs/w2_results.txt"
  done
done
echo "DONE $NAME $(date +%T)" >> "$ROOT/runs/w2_status.txt"
