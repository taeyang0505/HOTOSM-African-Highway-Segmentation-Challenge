#!/bin/bash
# Once per pod, after `bash pod/sync.sh w2` on the Mac: packages, decoded image packs, a self-check.
#
#   bash /workspace/hotosm/code/pod/w2_setup.sh
set -uo pipefail
ROOT="${POD_ROOT:-/workspace/hotosm}"; D="$ROOT/data"
cd "$ROOT/code"
python3 -m pip install -q --break-system-packages "opencv-python-headless==4.13.0.90" "timm==1.0.21" "scikit-image==0.25.2" \
    "shapely>=2.0" pyyaml scipy pillow pytest 2>&1 | tail -2
python3 -c "import torch, timm, cv2, skimage, shapely; print('torch', torch.__version__, '| timm', timm.__version__, '| cv2', cv2.__version__, '| gpus', torch.cuda.device_count())"
[ -f "$D/zindi/images_pack.npy" ] || python3 tools/pack_images.py --img-dir "$D/zindi/images" --out "$D/zindi/images_pack" --workers 16
[ -f "$D/external/_merged/images_pack.npy" ] || python3 tools/pack_images.py --img-dir "$D/external/_merged/images" --out "$D/external/_merged/images_pack" --workers 16
python3 -m pytest -q tests 2>&1 | tail -2
export HOTROAD_DATA="$D"
python3 pod/w2_check.py
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
