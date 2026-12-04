#!/bin/bash
# Zip the code, configs and the spatial folds file for upload as a private Kaggle dataset.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA="${HOTOSM_DATA:-$HOME/대회_data/HOTOSM}"
OUT="$DATA/kaggle"
mkdir -p "$OUT/bundle"
rm -rf "$OUT/bundle/hotroad_code"
mkdir -p "$OUT/bundle/hotroad_code"
cp -R "$ROOT/hotroad" "$ROOT/tools" "$ROOT/configs" "$ROOT/requirements.txt" "$OUT/bundle/hotroad_code/"
cp "$DATA/zindi/folds_spatial.csv" "$OUT/bundle/hotroad_code/"
find "$OUT/bundle" -name "__pycache__" -type d -prune -exec rm -rf {} +
(cd "$OUT/bundle" && rm -f ../hotroad_code.zip && zip -qr ../hotroad_code.zip hotroad_code)
ls -la "$OUT/hotroad_code.zip"
