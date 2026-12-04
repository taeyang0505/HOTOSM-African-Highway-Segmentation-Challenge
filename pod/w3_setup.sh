#!/bin/bash
# Once per pod, after `bash pod/sync.sh all` on the Mac: packages, the decoded image pack(s), tests.
#   bash /workspace/hotosm/code/pod/w3_setup.sh            (the external pack is built only if the external tiles are there)
set -uo pipefail
ROOT="${POD_ROOT:-/workspace/hotosm}"; D="$ROOT/data"
cd "$ROOT/code"
python3 -m pip install -q --break-system-packages "opencv-python-headless==4.13.0.90" "timm==1.0.21" "scikit-image==0.25.2" \
    "shapely>=2.0" pyyaml scipy pillow pytest scikit-learn 2>&1 | tail -2
python3 -c "import torch, timm, cv2, skimage, shapely, sklearn; print('torch', torch.__version__, '| timm', timm.__version__, '| gpu', torch.cuda.get_device_name(0))"
[ -f "$D/zindi/images_pack.npy" ] || python3 tools/pack_images.py --img-dir "$D/zindi/images" --out "$D/zindi/images_pack" --workers 32
if [ -d "$D/external/_merged/images" ] && [ ! -f "$D/external/_merged/images_pack.npy" ]; then
  python3 tools/pack_images.py --img-dir "$D/external/_merged/images" --out "$D/external/_merged/images_pack" --workers 32
fi
python3 -m pytest -q tests 2>&1 | tail -1
