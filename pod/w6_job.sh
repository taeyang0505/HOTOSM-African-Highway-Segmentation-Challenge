#!/bin/bash
# One wave-6 job (configs/w6) on the pod: train -> context inference on fold 0 -> leaderboard-style score (post_ctx_v5_ens, the
# submission post) -> threshold sweep -> context inference on the test tiles (ready for blending into a submission).
#
#   bash pod/w6_job.sh <gpu> <name> [extra train args...]      # name = configs/w6/<name>.yaml
#
# Modes: w2 = 2x2-tile windows (SAM 2 and every model trained on 512 px), w1s64 = 256-px windows, stride 64 (plain ViTs
# trained on 256 px). Test inference uses the first mode listed.
set -uo pipefail
GPU=$1; NAME=$2; shift 2
ROOT="${POD_ROOT:-/workspace/hotosm}"; CODE="${CODE:-$ROOT/code}"
export HOTROAD_DATA="$ROOT/data"
D="$HOTROAD_DATA"
export HOTROAD_IMAGE_PACK="$D/zindi/images_pack"
export OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 CUDA_VISIBLE_DEVICES=$GPU
OUT="$ROOT/runs/w6_${NAME}_f0"
CFG="configs/w6/$NAME.yaml"
cd "$CODE"
if [ "${SKIP_TRAIN:-0}" = "1" ] && [ -f "$OUT/best.pt" ]; then
  echo "=== scoring only $(date +%T)" >> "$OUT.log"
else
  python3 tools/train.py --cfg "$CFG" --out "$OUT" --workers "${WORKERS:-14}" "$@" > "$OUT.log" 2>&1 \
    || { echo "TRAIN FAILED $NAME $(date +%T)" >> "$ROOT/runs/w6_status.txt"; exit 1; }
fi
MODES="w2"
if grep -qE "vit_|eva02_" "$CFG" && ! grep -q "^size: 512" "$CFG"; then MODES="w1s64 w2"; fi
if grep -qE "vit_|eva02_" "$CFG" && grep -q "^size: 512" "$CFG"; then MODES="w2 w1s64"; fi
args_of() { if [ "$1" = "w1s64" ]; then echo "--window 1 --stride 64 --keep 64 --tta flip --batch-size 32"; else echo "--window 2 --keep 64 --tta flip --batch-size 16"; fi; }
for M in $MODES; do
  python3 tools/infer_stitch.py --ckpt "$OUT/best.pt" --data-dir "$D/zindi" --layout "$D/eda/layout.csv" --folds "$D/zindi/folds_spatial.csv" \
      --fold 0 $(args_of $M) --out "$OUT/val_ctx_$M.npz" >> "$OUT.log" 2>&1
  python3 tools/lb_estimate.py --probs "$OUT/val_ctx_$M.npz" --post configs/post_ctx_v5_ens.yaml --data-dir "$D/zindi" --layout "$D/eda/layout.csv" \
      --folds "$D/zindi/folds_spatial.csv" --profile lb --boot 20 --workers 8 2>/dev/null | grep "interior + city" \
      | sed "s/^/$NAME $M post_ctx_v5_ens /" >> "$ROOT/runs/w6_results.txt"
  python3 tools/eda_metric/candidates.py --probs "$OUT/val_ctx_$M.npz" --post configs/post_ctx_v5_ens.yaml \
      --out "$OUT/sweep_$M.npz" --thr 0.15 0.25 0.30 0.35 0.3965 0.45 0.50 --min-len 47.0628 --workers 8 2>/dev/null \
      | grep "thr" | sed "s/^/$NAME $M /" >> "$ROOT/runs/w6_sweep_$NAME.txt"
done
M=${MODES%% *}
python3 tools/infer_stitch.py --ckpt "$OUT/best.pt" --data-dir "$D/zindi" --csv Test.csv --layout "$D/eda/layout.csv" \
    $(args_of $M) --out "$OUT/test_ctx_$M.npz" >> "$OUT.log" 2>&1 \
  && echo "TEST $NAME $M $(date +%T)" >> "$ROOT/runs/w6_status.txt" \
  || echo "TEST FAILED $NAME $(date +%T)" >> "$ROOT/runs/w6_status.txt"
echo "DONE $NAME $(date +%T)" >> "$ROOT/runs/w6_status.txt"
