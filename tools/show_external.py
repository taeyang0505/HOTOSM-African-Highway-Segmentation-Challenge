"""Figure: training crops of the merged external set, exactly as the network will see them, with their labels.

    python -I tools/show_external.py --ext DATA/external/_merged --out docs/figures/external_examples.png [--per-city 5]

One row per city (the prefix of the area name). Crops are cut from neighbourhood mosaics with the training geometry
(rotation, zoom) and no colour changes; the OSM label is drawn in yellow. Use it to judge by eye whether the labels sit
on the roads and how completely each city is mapped.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.augment import apply_affine, random_affine, warp_image  # noqa: E402
from hotroad.dataset import Neighbourhood, load_rows  # noqa: E402
from hotroad.testlike import read_layout  # noqa: E402

K = 2
NAMES = {"acc": "Accra", "bla": "Blantyre", "bo": "Bo (Sierra Leone)", "dar": "Dar es Salaam", "zan": "Zanzibar", "map": "Maputo",
         "mon": "Monrovia", "bei": "Beira", "bke": "Bouake", "mwz": "Mwanza", "nga": "Ngaoundere", "dla": "Douala"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext", required=True)
    ap.add_argument("--csv", default="Train.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-city", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    ext = Path(args.ext)
    rows = load_rows(ext, args.csv, "images", "corner", 0.2953)
    with (ext / args.csv).open(encoding="utf-8", newline="") as fh:
        area_of = {r["ID"]: r.get("area", "") for r in csv.DictReader(fh)}
    nb = Neighbourhood(rows, read_layout(ext / "layout.csv"), ring=1, size=256)
    rng = np.random.default_rng(args.seed)
    cities = sorted({area_of[r["id"]].split("_")[0] for r in rows})
    strips = []
    for city in cities:
        pool = [r for r in rows if area_of[r["id"]].split("_")[0] == city and r["lines"] and nb.has(r["id"])]
        cells = []
        for i in rng.permutation(len(pool)):
            row = pool[int(i)]
            img, lines, src_valid = nb.build(row["id"])
            mat, _ = random_affine(rng, img.shape[:2], (256, 256), "any", (0.8, 1.25), True, nb.centre_box)
            crop, valid = warp_image(img, mat, (256, 256), src_valid)
            if valid.mean() < 0.9:
                continue
            big = cv2.resize(crop, (256 * K, 256 * K), interpolation=cv2.INTER_CUBIC)
            for ln in apply_affine(lines, mat):
                cv2.polylines(big, [np.round(np.asarray(ln) * K * 8).astype(np.int32).reshape(-1, 1, 2)], False, (255, 220, 0), 2, cv2.LINE_AA, 3)
            cells.append(big)
            if len(cells) >= args.per_city:
                break
        if not cells:
            continue
        while len(cells) < args.per_city:
            cells.append(np.full_like(cells[0], 255))
        strip = np.concatenate(cells, 1)
        head = np.full((40, strip.shape[1], 3), 34, np.uint8)
        n_city = sum(1 for r in rows if area_of[r["id"]].split("_")[0] == city)
        cv2.putText(head, f"{NAMES.get(city, city)}: {n_city} tiles", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (235, 235, 235), 2, cv2.LINE_AA)
        strips += [head, strip]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.cvtColor(np.concatenate(strips, 0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"{out}: {len(strips) // 2} cities")


if __name__ == "__main__":
    main()
