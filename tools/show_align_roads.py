"""Figure: training labels before and after the road-level alignment (tools/align_roads.py).

    python -I tools/show_align_roads.py --out docs/figures/align_roads.png [--tiles ID ...]
    python -I tools/show_align_roads.py --data-dir DATA/external/_merged --aligned DATA/external/_merged/Train_roads.csv \
        --out docs/figures/align_roads_external.png

Left: the tile. Right: the original OSM label (white) and the aligned label used for training (cyan).
Without --tiles: three tiles named in the earlier figures and three where the lines moved most.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.io import imread_rgb, parse_lines, read_rows  # noqa: E402

DATA = Path.home() / "대회_data" / "HOTOSM"
K = 3


def length(lines) -> float:
    return float(sum(np.hypot(*np.diff(np.asarray(ln, dtype=float), axis=0).T).sum() for ln in lines))


def draw(img, lines, colour, width):
    for ln in lines:
        cv2.polylines(img, [np.round(np.asarray(ln, dtype=float) * K * 8).astype(np.int32).reshape(-1, 1, 2)], False, colour, width, cv2.LINE_AA, 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiles", nargs="*", default=[])
    ap.add_argument("--aligned", default=str(DATA / "zindi" / "Train_aligned_roads.csv"))
    ap.add_argument("--data-dir", default=str(DATA / "zindi"), help="tiles and original labels (external: DATA/external/_merged)")
    args = ap.parse_args()
    data = Path(args.data_dir)
    old = {r["ID"]: parse_lines(r.get("geometry")) for r in read_rows(data / "Train.csv", ("ID",))}
    new = {r["ID"]: parse_lines(r.get("geometry")) for r in read_rows(args.aligned, ("ID",))}
    picks = list(args.tiles)
    if not picks:
        picks = [t for t in ("ID_000862", "ID_006218", "ID_005694") if t in old]
        rng = np.random.default_rng(0)
        cand = [t for t in old if old[t] and 300 < length(old[t]) < 900]
        score = []
        for t in rng.permutation(cand)[:1500]:
            a = np.zeros((256, 256), np.uint8)
            b = np.zeros((256, 256), np.uint8)
            cv2.polylines(a, [np.round(np.asarray(ln)).astype(np.int32).reshape(-1, 1, 2) for ln in old[t]], False, 1, 3)
            cv2.polylines(b, [np.round(np.asarray(ln)).astype(np.int32).reshape(-1, 1, 2) for ln in new[t]], False, 1, 3)
            score.append((float((a & ~b).sum()) / max(float(a.sum()), 1.0), t))       # share of the old line the new one left
        picks += [t for _, t in sorted(score, reverse=True)[:6 - len(picks)]]
    cells = []
    for t in picks:
        img = cv2.resize(imread_rgb(data / "images" / f"{t}.png"), (256 * K, 256 * K), interpolation=cv2.INTER_CUBIC)
        plain = img.copy()
        cv2.putText(plain, t, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        over = (img * 0.78).astype(np.uint8)
        draw(over, old[t], (255, 255, 255), 2)
        draw(over, new[t], (0, 229, 255), 2)
        cells.append(np.concatenate([plain, np.full((256 * K, 6, 3), 255, np.uint8), over], 1))
    grid = []
    for i in range(0, len(cells), 2):
        row = cells[i:i + 2]
        if len(row) < 2:
            row.append(np.full_like(row[0], 255))
        grid += [np.concatenate([row[0], np.full((row[0].shape[0], 10, 3), 255, np.uint8), row[1]], 1), np.full((8, row[0].shape[1] * 2 + 10, 3), 255, np.uint8)]
    head = np.full((44, grid[0].shape[1], 3), 34, np.uint8)
    cv2.line(head, (14, 22), (70, 22), (255, 255, 255), 4, cv2.LINE_AA)
    cv2.putText(head, "original OSM label", (82, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (235, 235, 235), 2, cv2.LINE_AA)
    cv2.line(head, (400, 22), (456, 22), (0, 229, 255), 4, cv2.LINE_AA)
    cv2.putText(head, "label after road-level alignment (training only)", (468, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (235, 235, 235), 2, cv2.LINE_AA)
    out = Path(args.out)
    cv2.imwrite(str(out), cv2.cvtColor(np.concatenate([head] + grid[:-1], 0), cv2.COLOR_RGB2BGR))
    print(f"{out}: {picks}")


if __name__ == "__main__":
    main()
