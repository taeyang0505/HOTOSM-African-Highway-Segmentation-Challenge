"""Figure: what the road-occlusion augmentation and the junction target look like on real training crops.

    python -I tools/show_aug.py --out docs/figures/occlusion_junction.png [--count 4] [--seed 5]

Per row: the training crop as it is | the same crop with stretches of labelled road covered (hotroad.augment.occlude_roads)
| the covered crop with what the network is asked to output: the road label (white) and the junction discs (yellow);
cyan outlines show where the covers were laid.
Crops are cut from neighbourhood mosaics exactly as in training (rotation, zoom); colour augmentation is left out so the
covers can be judged.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.augment import apply_affine, occlude_roads, random_affine, warp_image  # noqa: E402
from hotroad.dataset import Neighbourhood, load_rows, target_channels  # noqa: E402
from hotroad.testlike import read_folds, read_layout  # noqa: E402

DATA = Path.home() / "대회_data" / "HOTOSM"
K = 3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=4)
    ap.add_argument("--seed", type=int, default=5)
    args = ap.parse_args()
    rows = load_rows(DATA / "zindi", "Train.csv", "images", "corner", 0.2953)
    fold = read_folds(DATA / "zindi" / "folds_spatial.csv")[0]
    rows = [r for r in rows if fold.get(r["id"]) != 0]
    nb = Neighbourhood(rows, read_layout(DATA / "eda" / "layout.csv"), ring=1, size=256)
    rng = np.random.default_rng(args.seed)
    specs = [{"w_m": 6.0}, {"w_m": 2.0}, {"kind": "junction", "r_m": 2.5}]
    cells = []
    order = rng.permutation(len(rows))
    for i in order:
        row = rows[int(i)]
        if not nb.has(row["id"]) or len(row["lines"]) < 3:
            continue
        img, lines, src_valid = nb.build(row["id"])
        mat, zoom = random_affine(rng, img.shape[:2], (256, 256), "any", (0.8, 1.25), True, nb.centre_box)
        crop, valid = warp_image(img, mat, (256, 256), src_valid)
        lines = apply_affine(lines, mat)
        mpp = row["mpp"] / zoom
        y = target_channels(lines, 256, 256, specs, mpp)
        if valid.mean() < 0.999 or y[2].sum() < 60 or y[1].sum() < 900:      # full imagery, a junction, enough road
            continue
        covers: list = []
        covered = occlude_roads(rng, crop, lines, 3, valid=valid, log=covers)
        if len(covers) < 2:
            continue
        big = [cv2.resize(a, (256 * K, 256 * K), interpolation=cv2.INTER_CUBIC) for a in (crop, covered, covered)]
        over = (big[2] * 0.8).astype(np.uint8)
        disc = cv2.resize(y[2], (256 * K, 256 * K), interpolation=cv2.INTER_LINEAR)
        over = (over * (1 - 0.55 * disc[..., None]) + np.array([255, 220, 0]) * 0.55 * disc[..., None]).astype(np.uint8)
        for ln in lines:
            cv2.polylines(over, [np.round(np.asarray(ln) * K * 8).astype(np.int32).reshape(-1, 1, 2)], False, (255, 255, 255), 2, cv2.LINE_AA, 3)
        for c in covers:                                           # where the covers are (cyan outline)
            cv2.polylines(over, [np.round(c * K * 8).astype(np.int32).reshape(-1, 1, 2)], True, (0, 229, 255), 2, cv2.LINE_AA, 3)
        gap = np.full((256 * K, 6, 3), 255, np.uint8)
        cells.append(np.concatenate([big[0], gap, big[1], gap, over], 1))
        if len(cells) >= args.count:
            break
    head = np.full((46, cells[0].shape[1], 3), 34, np.uint8)
    for k, text in enumerate(("training crop", "road stretches covered (labels kept)", "target: road + junctions (cyan = covers)")):
        cv2.putText(head, text, (12 + k * (256 * K + 6), 31), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (235, 235, 235), 2, cv2.LINE_AA)
    rows_img = [head]
    for c in cells:
        rows_img += [c, np.full((6, c.shape[1], 3), 255, np.uint8)]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.cvtColor(np.concatenate(rows_img[:-1], 0), cv2.COLOR_RGB2BGR))
    print(f"{out}: {len(cells)} crops")


if __name__ == "__main__":
    main()
