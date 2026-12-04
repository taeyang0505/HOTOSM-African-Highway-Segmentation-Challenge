"""Recover which tiles are neighbours by matching tile borders, and lay the tiles out on a grid.

    python -I tools/eda_layout.py --data-dir /path/to/zindi --out /path/to/eda

Zoom-19 tiles cut from one mosaic continue seamlessly into their neighbours, so the last
pixel column of a tile is almost identical to the first column of the tile on its right.
The competition's train/test split is made of spatial blocks inside each city, so a
validation split has to be spatial too; this script provides the layout for that.
Writes layout.csv (ID, split, component, x, y) and prints summary statistics.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")

import argparse
import csv
import sys
from collections import Counter, deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.io import imread_rgb, read_rows  # noqa: E402


def best_matches(a: np.ndarray, b: np.ndarray, chunk: int = 1024):
    """For every row of a: index of the nearest row of b, its mean abs-ish distance, and the runner-up's."""
    b2 = (b ** 2).sum(1)
    idx = np.empty(len(a), dtype=np.int64)
    d1 = np.empty(len(a), dtype=np.float32)
    d2 = np.empty(len(a), dtype=np.float32)
    for s in range(0, len(a), chunk):
        q = a[s:s + chunk]
        d = (q ** 2).sum(1)[:, None] + b2[None] - 2.0 * q @ b.T
        r = np.arange(len(q))
        d[r, s + r] = np.inf                                   # a tile is not its own neighbour
        j = d.argmin(1)
        idx[s:s + chunk] = j
        d1[s:s + chunk] = d[r, j]
        d[r, j] = np.inf
        d2[s:s + chunk] = d.min(1)
    scale = a.shape[1]
    return idx, np.sqrt(np.maximum(d1, 0) / scale), np.sqrt(np.maximum(d2, 0) / scale)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-rms", type=float, default=1e9)
    ap.add_argument("--ratio", type=float, default=0.8)
    ap.add_argument("--depth", type=int, default=2, help="pixel rows/columns averaged at each border")
    ap.add_argument("--smooth", type=int, default=5, help="box filter length along the border")
    args = ap.parse_args()
    d = Path(args.data_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    split = {r["ID"]: "train" for r in read_rows(d / "Train.csv", ("ID",))}
    split.update({r["ID"]: "test" for r in read_rows(d / "Test.csv", ("ID",))})
    ids = sorted(split)
    n = len(ids)
    edges = {k: np.empty((n, 768), dtype=np.float32) for k in "LRTB"}
    flat = np.empty(n, dtype=np.float32)
    k, box = args.depth, np.ones(args.smooth, dtype=np.float32) / args.smooth

    def strip(band: np.ndarray) -> np.ndarray:
        """(256, 3) border profile, low-passed along the border: fine texture differs between
        neighbouring pixel rows even inside one mosaic, the coarse profile does not."""
        return np.stack([np.convolve(band[:, c], box, mode="same") for c in range(3)], axis=1).ravel()

    for i, tile in enumerate(ids):
        img = imread_rgb(d / "images" / f"{tile}.png").astype(np.float32)
        edges["L"][i], edges["R"][i] = strip(img[:, :k].mean(1)), strip(img[:, -k:].mean(1))
        edges["T"][i], edges["B"][i] = strip(img[:k].mean(0)), strip(img[-k:].mean(0))
        flat[i] = img.std()
    print(f"loaded {n} tiles; {int((flat < 8).sum())} are nearly uniform (ambiguous borders)")

    def links(a, b):
        j, d1, d2 = best_matches(edges[a], edges[b])
        jb, e1, _ = best_matches(edges[b], edges[a])
        ok = (d1 < args.max_rms) & (d1 < args.ratio * d2) & (jb[j] == np.arange(n))
        return {int(i): int(j[i]) for i in np.nonzero(ok)[0]}, d1

    right, d_r = links("R", "L")       # right[i] = tile to the right of i
    below, d_b = links("B", "T")
    print(f"right neighbours found for {len(right)} tiles, bottom neighbours for {len(below)}")
    print(f"border RMS of accepted links: median {np.median([d_r[i] for i in right]):.1f}; "
          f"of rejected best candidates: median {np.median([d_r[i] for i in range(n) if i not in right]):.1f}")

    # grid coordinates by breadth-first search over the links
    nbr = {i: [] for i in range(n)}
    for i, j in right.items():
        nbr[i].append((j, 1, 0))
        nbr[j].append((i, -1, 0))
    for i, j in below.items():
        nbr[i].append((j, 0, 1))
        nbr[j].append((i, 0, -1))
    comp = -np.ones(n, dtype=np.int64)
    xy = np.zeros((n, 2), dtype=np.int64)
    conflicts = 0
    sizes = []
    for start in range(n):
        if comp[start] >= 0:
            continue
        c = len(sizes)
        comp[start] = c
        queue = deque([start])
        count = 0
        while queue:
            i = queue.popleft()
            count += 1
            for j, dx, dy in nbr[i]:
                want = xy[i] + (dx, dy)
                if comp[j] < 0:
                    comp[j] = c
                    xy[j] = want
                    queue.append(j)
                elif (xy[j] != want).any():
                    conflicts += 1
        sizes.append(count)
    sizes = np.array(sizes)
    print(f"components: {len(sizes)}; largest {sorted(sizes.tolist(), reverse=True)[:10]}; "
          f"tiles in components of >= 20: {int(sizes[sizes >= 20].sum())}; singletons: {int((sizes == 1).sum())}; "
          f"layout conflicts: {conflicts}")

    is_test = np.array([split[t] == "test" for t in ids])
    pairs = list(right.items()) + list(below.items())
    kinds = Counter(("test" if is_test[i] else "train") + "-" + ("test" if is_test[j] else "train") for i, j in pairs)
    print(f"links by split: {dict(kinds)}")
    num = np.array([int(t.split("_")[1]) for t in ids])
    gaps = np.array([abs(num[i] - num[j]) for i, j in pairs])
    print(f"|ID difference| between linked tiles: median {np.median(gaps):.0f}, 5% {np.percentile(gaps, 5):.0f}, "
          f"share equal to 1: {100 * np.mean(gaps == 1):.1f}%")
    for name, mask in (("train", ~is_test), ("test", is_test)):
        deg = np.array([len(nbr[i]) for i in np.nonzero(mask)[0]])
        same = np.array([sum(is_test[j] == is_test[i] for j, _, _ in nbr[i]) for i in np.nonzero(mask)[0]])
        print(f"{name}: tiles with 4 neighbours {100 * np.mean(deg == 4):.0f}%, none {100 * np.mean(deg == 0):.0f}%; "
              f"mean neighbours {deg.mean():.2f}, of which same split {same.mean():.2f}")
    with (out / "layout.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["ID", "split", "component", "x", "y", "n_neighbours"])
        for i, tile in enumerate(ids):
            writer.writerow([tile, split[tile], int(comp[i]), int(xy[i, 0]), int(xy[i, 1]), len(nbr[i])])
    print(f"wrote {out / 'layout.csv'}")

    # picture of the biggest component: train = grey, test = red
    big = int(np.argmax(sizes))
    sel = np.nonzero(comp == big)[0]
    x0, y0 = xy[sel].min(0)
    w, h = xy[sel].max(0) - (x0, y0) + 1
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    for i in sel:
        canvas[xy[i, 1] - y0, xy[i, 0] - x0] = (220, 60, 60) if is_test[i] else (170, 170, 170)
    import cv2
    scale = max(1, 900 // max(w, h))
    big_img = cv2.resize(canvas, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(out / "layout_largest.png"), big_img[..., ::-1])
    print(f"largest component spans {w} x {h} tiles; picture: {out / 'layout_largest.png'}")


if __name__ == "__main__":
    main()
