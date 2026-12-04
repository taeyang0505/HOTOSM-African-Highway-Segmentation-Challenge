#!/usr/bin/env bash
# Prepare a RunPod PyTorch pod for pod/queue.py. Safe to run again at any time.
#
#   bash pod/setup.sh              # on the pod, from /workspace/hotosm/code (after pod/sync.sh)
#   bash pod/setup.sh --no-check   # packages and machine report only, skip pod/selfcheck.py
#
# Installs only the packages the code imports and the image lacks (the code itself is not installed:
# every tool adds the repository root to sys.path, as on Kaggle). torch and numpy are never replaced.
set -uo pipefail

ROOT="${POD_ROOT:-/workspace/hotosm}"
PY="${PYTHON:-$(command -v python3 || command -v python || true)}"
CHECK=1
[ "${1:-}" = "--no-check" ] && CHECK=0
[ -n "$PY" ] || { echo "no python on this machine"; exit 1; }
mkdir -p "$ROOT/code" "$ROOT/data" "$ROOT/runs"

has() { "$PY" -c "import $1" >/dev/null 2>&1; }
has torch || { echo "torch is missing: start the pod from a PyTorch image (e.g. RunPod PyTorch 2.x)"; exit 1; }

# constraints: whatever torch / numpy the image ships stay exactly as they are
CONS="$(mktemp)"
"$PY" -m pip freeze 2>/dev/null | grep -i -E '^(torch|torchvision|torchaudio|numpy)==' > "$CONS" || true
echo "kept as installed: $(tr '\n' ' ' < "$CONS")"

install() {   # install IMPORT_NAME PINNED_SPEC FALLBACK_SPEC
  local mod="$1" pinned="$2" fallback="$3"
  if has "$mod"; then return 0; fi
  echo "--- installing $pinned"
  "$PY" -m pip install -q --disable-pip-version-check -c "$CONS" "$pinned" && has "$mod" && return 0
  echo "--- $pinned did not install cleanly, trying $fallback"
  "$PY" -m pip install -q --disable-pip-version-check -c "$CONS" "$fallback" && has "$mod" && return 0
  echo "!!! could not install $mod"
  return 1
}

has numpy || "$PY" -m pip install -q --disable-pip-version-check "numpy==1.26.4"
NUMPY_MAJOR="$("$PY" -c 'import numpy; print(numpy.__version__.split(".")[0])' 2>/dev/null || echo 1)"
if [ "$NUMPY_MAJOR" = "1" ]; then CV_SPEC="opencv-python-headless<4.12"; else CV_SPEC="opencv-python-headless"; fi

FAILED=0
install yaml    "pyyaml==6.0.2"        "pyyaml"         || FAILED=1
install scipy   "scipy==1.15.3"        "scipy"          || FAILED=1
install PIL     "pillow==10.3.0"       "pillow"         || FAILED=1
install cv2     "$CV_SPEC"             "opencv-python-headless" || FAILED=1
install skimage "scikit-image==0.25.2" "scikit-image"   || FAILED=1
# shapely 2.x and timm 1.x APIs are required: replace older ones if the image has them
"$PY" -c 'import shapely, sys; sys.exit(0 if int(shapely.__version__.split(".")[0]) >= 2 else 1)' >/dev/null 2>&1 \
  || "$PY" -m pip install -q --disable-pip-version-check -c "$CONS" "shapely==2.1.2" \
  || "$PY" -m pip install -q --disable-pip-version-check -c "$CONS" "shapely>=2.0" || FAILED=1
"$PY" -c 'import timm, sys; sys.exit(0 if int(timm.__version__.split(".")[0]) >= 1 else 1)' >/dev/null 2>&1 \
  || "$PY" -m pip install -q --disable-pip-version-check -c "$CONS" "timm==1.0.21" \
  || "$PY" -m pip install -q --disable-pip-version-check -c "$CONS" "timm>=1.0" || FAILED=1
rm -f "$CONS"

echo
echo "===== packages"
"$PY" - <<'EOF'
import importlib, sys
print("python", sys.version.split()[0])
for mod in ("torch", "numpy", "timm", "scipy", "cv2", "shapely", "skimage", "PIL", "yaml"):
    try:
        m = importlib.import_module(mod)
        print(f"{mod:8s} {getattr(m, '__version__', '?')}")
    except Exception as exc:
        print(f"{mod:8s} MISSING ({exc})")
import torch
if tuple(int(v) for v in torch.__version__.split("+")[0].split(".")[:2]) < (2, 3):
    print("!!! torch is older than 2.3: hotroad/train.py needs torch.amp.GradScaler - use a newer PyTorch template")
print("cuda available:", torch.cuda.is_available(), "| cuda", torch.version.cuda, "| cudnn", torch.backends.cudnn.version())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  GPU {i}: {p.name}, {p.total_memory / 2**30:.0f} GB")
if torch.cuda.is_available():
    try:
        bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        bf16 = torch.cuda.is_bf16_supported()
    print("  native bf16 (the trainer's AMP dtype on this GPU):", bf16)
EOF

echo
echo "===== machine"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv,noheader
echo "CPUs visible: $(nproc 2>/dev/null || echo '?')   cgroup quota: $(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo 'n/a')"
free -g 2>/dev/null | sed -n '1,2p'
df -h "$ROOT" /dev/shm 2>/dev/null
SHM_KB="$(df -k /dev/shm 2>/dev/null | awk 'NR==2 {print $2}')"
if [ -n "${SHM_KB:-}" ] && [ "$SHM_KB" -lt 2000000 ]; then
  echo "!!! /dev/shm is only $((SHM_KB / 1024)) MB: data-loader workers pass batches through it and will crash."
  mount -o remount,size=16G /dev/shm 2>/dev/null && echo "    remounted at 16 GB" \
    || echo "    could not remount it; recreate the pod with a larger shared memory size"
fi

echo
echo "===== folders"
for d in code/hotroad code/tools code/configs/w1 code/pod data/zindi/images data/eda; do
  if [ -e "$ROOT/$d" ]; then echo "ok       $ROOT/$d"; else echo "MISSING  $ROOT/$d   (run pod/sync.sh on the Mac)"; fi
done

if [ "$FAILED" != "0" ]; then echo; echo "!!! some packages are missing - fix that before starting the queue"; exit 1; fi
if [ "$CHECK" = "1" ] && [ -f "$ROOT/code/pod/selfcheck.py" ] && [ -d "$ROOT/data/zindi/images" ]; then
  echo
  echo "===== pod/selfcheck.py"
  cd "$ROOT/code" && "$PY" pod/selfcheck.py --root "$ROOT"
fi
