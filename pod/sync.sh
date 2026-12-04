#!/usr/bin/env bash
# Copy the code and the training data from this Mac to the pod.
#
#   export POD_HOST=203.0.113.7 POD_PORT=40123          # from RunPod's "SSH over exposed TCP" line
#   export POD_KEY=~/.ssh/id_ed25519                    # optional (this is the default); no spaces in the path
#   bash pod/sync.sh            # code + data
#   bash pod/sync.sh code       # code only (a few seconds; run it again after every code or config change)
#   bash pod/sync.sh data       # data only (1.7 GB of tiles; only changed files travel on a repeat)
#
# On the pod:  /workspace/hotosm/code/{hotroad,tools,configs,pod,tests}
#              /workspace/hotosm/data/zindi/{Train.csv,Test.csv,SampleSubmission.csv,folds_spatial.csv,Train_aligned.csv,images/}
#              /workspace/hotosm/data/eda/layout.csv
# Only these named files are sent - nothing else from the data folder.
# The queue runs from its own snapshot of the code, so a code sync never disturbs running jobs.
set -euo pipefail

: "${POD_HOST:?set POD_HOST (the IP, or user@IP, of the SSH over exposed TCP line)}"
: "${POD_PORT:?set POD_PORT}"
POD_KEY="${POD_KEY:-$HOME/.ssh/id_ed25519}"
POD_ROOT="${POD_ROOT:-/workspace/hotosm}"
DATA="${HOTOSM_DATA:-$HOME/대회_data/HOTOSM}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
WHAT="${1:-all}"
case "$POD_HOST" in *@*) TARGET="$POD_HOST" ;; *) TARGET="root@$POD_HOST" ;; esac
[ -f "$POD_KEY" ] || { echo "no SSH key at $POD_KEY (set POD_KEY)"; exit 1; }
SSH_OPTS="-p $POD_PORT -i $POD_KEY -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30"
RSH="ssh $SSH_OPTS"
remote() { ssh $SSH_OPTS "$TARGET" "$@"; }
export COPYFILE_DISABLE=1          # no ._* files from macOS tar

T0=$(date +%s)
remote "mkdir -p '$POD_ROOT/code' '$POD_ROOT/data/zindi/images' '$POD_ROOT/data/eda' '$POD_ROOT/runs'"
if remote "command -v rsync >/dev/null 2>&1 || (apt-get update -qq >/dev/null 2>&1 && apt-get install -y -qq rsync >/dev/null 2>&1 && command -v rsync >/dev/null 2>&1)"; then
  USE_RSYNC=1
else
  USE_RSYNC=0
  echo "no rsync on the pod: falling back to tar over ssh (everything is sent again each time)"
fi

sync_code() {
  local items="hotroad tools configs pod"
  [ -d "$HERE/tests" ] && items="$items tests"
  [ -f "$HERE/requirements.txt" ] && items="$items requirements.txt"
  if [ "$USE_RSYNC" = "1" ]; then
    # shellcheck disable=SC2086
    (cd "$HERE" && rsync -az --delete --exclude '__pycache__' --exclude '.DS_Store' --exclude '.pytest_cache' \
        -e "$RSH" $items "$TARGET:$POD_ROOT/code/")
  else
    remote "cd '$POD_ROOT/code' && rm -rf hotroad tools configs pod tests"
    # shellcheck disable=SC2086
    (cd "$HERE" && tar --exclude '__pycache__' --exclude '.DS_Store' --exclude '.pytest_cache' -czf - $items) \
      | remote "tar -C '$POD_ROOT/code' -xzf -"
  fi
  echo "code: $(remote "find '$POD_ROOT/code' -type f | wc -l" | tr -d ' ') files on the pod, $(remote "ls '$POD_ROOT/code/configs/w1' | wc -l" | tr -d ' ') wave-1 configs"
}

sync_data() {
  local f
  for f in zindi/Train.csv zindi/Test.csv zindi/SampleSubmission.csv zindi/folds_spatial.csv zindi/Train_aligned.csv eda/layout.csv; do
    [ -f "$DATA/$f" ] || { echo "missing $DATA/$f"; exit 1; }
  done
  [ -d "$DATA/zindi/images" ] || { echo "missing $DATA/zindi/images"; exit 1; }
  local n_local
  n_local=$(find "$DATA/zindi/images" -maxdepth 1 -name '*.png' | wc -l | tr -d ' ')
  echo "data: sending 5 CSV files, layout.csv and $n_local tiles ($(du -sh "$DATA/zindi/images" | cut -f1)) ..."
  if [ "$USE_RSYNC" = "1" ]; then
    rsync -az -e "$RSH" "$DATA/zindi/Train.csv" "$DATA/zindi/Test.csv" "$DATA/zindi/SampleSubmission.csv" \
        "$DATA/zindi/folds_spatial.csv" "$DATA/zindi/Train_aligned.csv" "$TARGET:$POD_ROOT/data/zindi/"
    rsync -az -e "$RSH" "$DATA/eda/layout.csv" "$TARGET:$POD_ROOT/data/eda/"
    rsync -a --include '*.png' --exclude '*' -e "$RSH" "$DATA/zindi/images/" "$TARGET:$POD_ROOT/data/zindi/images/"
  else
    (cd "$DATA/zindi" && tar -cf - Train.csv Test.csv SampleSubmission.csv folds_spatial.csv Train_aligned.csv) \
      | remote "tar -C '$POD_ROOT/data/zindi' -xf -"
    (cd "$DATA/eda" && tar -cf - layout.csv) | remote "tar -C '$POD_ROOT/data/eda' -xf -"
    (cd "$DATA/zindi" && find images -maxdepth 1 -name '*.png' -print0 | tar --null -T - -cf -) \
      | remote "tar -C '$POD_ROOT/data/zindi' -xf -"
  fi
  local n_remote
  n_remote=$(remote "find '$POD_ROOT/data/zindi/images' -maxdepth 1 -name '*.png' | wc -l" | tr -d ' ')
  echo "data: $n_remote of $n_local tiles on the pod"
  [ "$n_remote" = "$n_local" ] || { echo "tile count differs - run 'bash pod/sync.sh data' again"; exit 1; }
}

sync_ext() {
  # wave 2: the aligned competition labels and the merged external set (tools/external_merge.py). The images folder
  # holds links into the area folders, so rsync follows them (-L); needs rsync on the pod.
  local m="$DATA/external/_merged"
  [ -f "$m/Train.csv" ] || { echo "missing $m/Train.csv (run external/prepare.sh)"; exit 1; }
  [ "$USE_RSYNC" = "1" ] || { echo "the external set needs rsync on the pod"; exit 1; }
  remote "mkdir -p '$POD_ROOT/data/external/_merged/images'"
  rsync -az -e "$RSH" "$DATA/zindi/Train_aligned_field.csv" "$TARGET:$POD_ROOT/data/zindi/"
  rsync -az -e "$RSH" "$m/Train.csv" "$m/layout.csv" "$m/SOURCES.csv" "$TARGET:$POD_ROOT/data/external/_merged/"
  [ -f "$m/Train_weighted.csv" ] && rsync -az -e "$RSH" "$m/Train_weighted.csv" "$TARGET:$POD_ROOT/data/external/_merged/"
  local n_local n_remote
  n_local=$(find "$m/images" -maxdepth 1 -name '*.png' | wc -l | tr -d ' ')
  echo "external: sending $n_local tiles ..."
  rsync -aL --delete --include '*.png' --exclude '*' -e "$RSH" "$m/images/" "$TARGET:$POD_ROOT/data/external/_merged/images/"
  n_remote=$(remote "find '$POD_ROOT/data/external/_merged/images' -maxdepth 1 -name '*.png' | wc -l" | tr -d ' ')
  echo "external: $n_remote of $n_local tiles on the pod"
  [ "$n_remote" = "$n_local" ] || { echo "tile count differs - run 'bash pod/sync.sh ext' again"; exit 1; }
}

case "$WHAT" in
  code) sync_code ;;
  data) sync_data ;;
  ext)  sync_ext ;;
  all)  sync_code; sync_data ;;
  w2)   sync_code; sync_data; sync_ext ;;
  *) echo "usage: bash pod/sync.sh [all|code|data|ext|w2]"; exit 2 ;;
esac
echo "done in $(( $(date +%s) - T0 )) s -> $TARGET:$POD_ROOT"
