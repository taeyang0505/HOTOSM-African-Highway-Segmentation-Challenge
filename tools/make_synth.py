"""Generate a small synthetic dataset in the competition layout.

It exists to exercise the whole pipeline (labels -> training -> inference ->
post-processing -> scoring -> submission) before, and independently of, the real data.

    python tools/make_synth.py --out /path/to/synth --n-train 400 --n-test 100
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import shapely
from shapely.geometry import LineString, box

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.io import EMPTY_WKT, imwrite_rgb, lines_to_wkt  # noqa: E402

SIZE = 256


def _border_point(rng, size):
    side = rng.integers(4)
    t = rng.uniform(0.1, 0.9) * size
    return np.array([(t, 0.0), (size, t), (t, size), (0.0, t)][side])


def _curve(p0, p1, rng, bend, n=28):
    mid = (p0 + p1) / 2 + rng.normal(0, bend, 2)
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * mid + t ** 2 * p1


def random_network(rng, size=SIZE):
    """Random roads with real junction vertices, clipped to the tile."""
    lines = []
    for _ in range(int(rng.integers(1, 4))):
        for _try in range(20):
            p0, p1 = _border_point(rng, size), _border_point(rng, size)
            if np.hypot(*(p0 - p1)) > 0.5 * size:
                break
        lines.append(_curve(p0, p1, rng, 0.07 * size))
    for _ in range(int(rng.integers(0, 3))):
        parent = lines[int(rng.integers(len(lines)))]
        start = parent[int(rng.integers(5, len(parent) - 5))]
        if rng.random() < 0.3:                       # dead-end street
            ang = rng.uniform(0, 2 * np.pi)
            end = start + rng.uniform(25, 80) * np.array([np.cos(ang), np.sin(ang)])
        else:
            end = _border_point(rng, size)
        if np.hypot(*(end - start)) > 20:
            lines.append(_curve(start, end, rng, 0.03 * size, n=16))
    merged = shapely.unary_union([LineString(np.round(ln, 3)) for ln in lines])   # nodes every crossing
    clipped = merged.intersection(box(0, 0, size, size))
    out = []
    for geom in getattr(clipped, "geoms", [clipped]):
        if geom.geom_type == "LineString" and geom.length > 1.0:
            out.append(np.asarray(geom.coords, dtype=np.float64))
    return out


def render(rng, lines, mpp, size=SIZE):
    base = np.array([rng.uniform(70, 140), rng.uniform(90, 150), rng.uniform(60, 110)])
    low = cv2.resize(rng.normal(0, 18, (8, 8, 3)).astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC)
    img = base[None, None] + low + rng.normal(0, 7, (size, size, 3))
    for _ in range(int(rng.integers(0, 10))):        # roofs: bright rectangles that are not roads
        cx, cy = rng.uniform(0, size, 2)
        w, h = rng.uniform(6, 22, 2)
        rect = cv2.boxPoints(((float(cx), float(cy)), (float(w), float(h)), float(rng.uniform(0, 180))))
        cv2.fillPoly(img, [rect.astype(np.int32)], tuple(float(v) for v in rng.uniform(120, 230, 3)))
    layer = np.zeros((size, size), dtype=np.float32)
    width = max(2, int(round(rng.uniform(3.0, 7.0) / mpp)))
    for ln in lines:
        pts = np.round((ln - 0.5) * 16).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(layer, [pts], False, 1.0, width, cv2.LINE_AA, 4)
    layer = cv2.GaussianBlur(layer, (0, 0), 0.8)[..., None]
    tone = rng.uniform(150, 215)
    road = np.array([tone, tone * rng.uniform(0.9, 1.0), tone * rng.uniform(0.75, 0.95)])
    img = img * (1 - layer) + road[None, None] * layer + rng.normal(0, 4, (size, size, 3)) * layer
    for _ in range(int(rng.integers(0, 4))):         # tree crowns that hide a bit of road
        cx, cy = rng.uniform(0, size, 2)
        cv2.circle(img, (int(cx), int(cy)), int(rng.uniform(4, 11)), (40.0, float(rng.uniform(70, 110)), 35.0), -1)
    return np.clip(img, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-train", type=int, default=400)
    ap.add_argument("--n-test", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    train, test = [], []
    total = args.n_train + args.n_test
    test_ids = set(rng.choice(total, args.n_test, replace=False).tolist())
    for i in range(total):
        tile_id = f"ID_{i + 1:06d}"
        mpp = float(np.round(rng.uniform(0.3, 0.6), 4))
        lines = [] if rng.random() < 0.15 else random_network(rng)
        imwrite_rgb(out / "images" / f"{tile_id}.png", render(rng, lines, mpp))
        (test if i in test_ids else train).append((tile_id, lines_to_wkt(lines, 3), mpp))

    def dump(name, rows, header):
        with (out / name).open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(header)
            writer.writerows(rows)

    dump("Train.csv", train, ["ID", "geometry", "metres_per_pixel"])
    dump("Test.csv", [(i, m) for i, _, m in test], ["ID", "metres_per_pixel"])
    dump("TestTruth.csv", test, ["ID", "geometry", "metres_per_pixel"])
    dump("SampleSubmission.csv", [(i, EMPTY_WKT, "") for i, _, _ in test], ["ID", "geometry", "metres_per_pixel"])
    print(f"wrote {len(train)} train and {len(test)} test tiles to {out}")


if __name__ == "__main__":
    main()
