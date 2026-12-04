"""Seam-continuous label alignment: turn the per-tile shifts of tools/align_labels.py into a smooth displacement field.

    python -I tools/align_labels.py --probs oof/f*.npz --post POST.yaml --data-dir DATA/zindi \
        --out DATA/zindi/Train_aligned.csv --report DATA/eda/align_report.json
    python -I tools/align_field.py --data-dir DATA/zindi --report DATA/eda/align_report.json \
        --layout DATA/eda/layout.csv --out DATA/zindi/Train_aligned_field.csv [--own 0.375]

Why: one rigid shift per tile moves a road by different amounts on the two sides of a tile seam, so in the neighbourhood
mosaics the network is trained on, 56% of the road ends at seams no longer met their continuation (by more than 2 px).
Here every point of a label line is moved by a shift interpolated between tile centres: within --own (as a fraction of
the tile, 0.375 = 96 px) of its tile's centre the tile's own shift applies; from there to the seam the shift blends
bilinearly into the neighbours', so both sides of a seam move alike. Tiles without a fitted shift take the mean of
their fitted edge neighbours. Lines that reach the tile border are prolonged first so they still reach it afterwards.

Only training targets are changed (configs: data.train_labels); validation and the leaderboard keep the original lines.
This is the tool that wrote DATA/zindi/Train_aligned_field.csv (wave 1: +0.007 on fold 0 for ConvNeXt-tiny).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, box

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.io import lines_to_wkt, parse_lines, read_rows, to_float  # noqa: E402
from hotroad.testlike import read_layout  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--csv", default="Train.csv")
    ap.add_argument("--report", required=True, help="per-tile shifts in metres (tools/align_labels.py --report)")
    ap.add_argument("--layout", required=True)
    ap.add_argument("--own", type=float, default=0.375, help="share of the tile around its centre that keeps the tile's own shift")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    own = float(args.own)
    rows = read_rows(Path(args.data_dir) / args.csv)
    orig = {r["ID"]: parse_lines(r["geometry"]) for r in rows}
    mpp = {r["ID"]: to_float(r["metres_per_pixel"]) for r in rows}
    rep = {t: np.array(v) for t, v in json.load(open(args.report)).items()}
    layout = read_layout(args.layout)
    cells = defaultdict(list)
    for t, p in layout.items():
        cells[p].append(t)
    at = {p: ts[0] for p, ts in cells.items() if len(ts) == 1}            # contested cells are left out
    shift = {t: -rep[t] / mpp[t] for t in rep}                            # move in pixels applied to the labels (rigid version)
    filled = dict(shift)
    for p, t in at.items():                                               # tiles without a fit: mean of the fitted edge neighbours
        if t in shift:
            continue
        c, x, y = p
        near = [shift[u] for u in (at.get((c, x + 1, y)), at.get((c, x - 1, y)), at.get((c, x, y + 1)), at.get((c, x, y - 1))) if u in shift]
        filled[t] = np.mean(near, axis=0) if near else np.zeros(2)

    def field(t, pts):
        """Move (px) at local points of tile t: bilinear between the centres of the 4 tiles around each point."""
        if t not in layout or at.get(layout[t]) != t:
            return np.tile(filled.get(t, np.zeros(2)), (len(pts), 1))
        c, x, y = layout[t]
        u = np.clip((pts[:, 0] - 128.0) / 256.0, -0.5, 0.5)
        v = np.clip((pts[:, 1] - 128.0) / 256.0, -0.5, 0.5)
        out = np.zeros((len(pts), 2))
        for sx in (-1, 1):
            for sy in (-1, 1):
                m = ((u >= 0) if sx > 0 else (u < 0)) & ((v >= 0) if sy > 0 else (v < 0))
                if not m.any():
                    continue
                corners = [t, at.get((c, x + sx, y)), at.get((c, x, y + sy)), at.get((c, x + sx, y + sy))]
                vals = [filled.get(k) if k is not None else None for k in corners]
                have = [w for w in vals if w is not None]
                mean = np.mean(have, axis=0)
                vals = [w if w is not None else mean for w in vals]
                wu = 0.5 * np.clip((np.abs(u[m])[:, None] - own) / (0.5 - own), 0, 1)
                wv = 0.5 * np.clip((np.abs(v[m])[:, None] - own) / (0.5 - own), 0, 1)
                out[m] = (1 - wu) * (1 - wv) * vals[0] + wu * (1 - wv) * vals[1] + (1 - wu) * wv * vals[2] + wu * wv * vals[3]
        return out

    frame = box(0.0, 0.0, 256.0, 256.0)

    def move_field(t, lines, step=8.0):
        out = []
        reach = float(np.abs(filled.get(t, np.zeros(2))).max()) + 20.0
        for ln in lines:
            p = np.asarray(ln, dtype=np.float64)
            for end in (0, -1):                                           # as shift_lines: prolong ends that sit on the border
                q = p[end]
                if min(q[0], q[1], 256 - q[0], 256 - q[1]) > 1e-6:
                    continue
                w = q - p[1 if end == 0 else -2]
                nrm = float(np.hypot(*w))
                if nrm > 1e-9:
                    extra = q + w / nrm * reach
                    p = np.vstack([extra, p]) if end == 0 else np.vstack([p, extra])
            dense = [p[0]]
            for a, b in zip(p[:-1], p[1:]):
                k = max(1, int(np.ceil(np.hypot(*(b - a)) / step)))
                dense.extend(a + (b - a) * (i / k) for i in range(1, k + 1))
            dense = np.array(dense)
            geom = LineString(dense + field(t, dense)).intersection(frame)
            for part in getattr(geom, "geoms", [geom]):
                if part.geom_type == "LineString" and part.length > 0:
                    cc = np.round(np.asarray(part.coords, dtype=np.float64), 2)
                    cc = cc[np.r_[True, np.any(np.diff(cc, axis=0) != 0, axis=1)]]
                    if len(cc) >= 2:
                        out.append(cc)
        return out

    new, moved = {}, 0
    for t in orig:
        new[t] = move_field(t, orig[t]) if orig[t] and (t in filled and np.abs(filled[t]).sum() > 0 or t in layout) else orig[t]
        if orig[t] and not new[t]:
            new[t] = orig[t]
        moved += int(new[t] is not orig[t])
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["ID", "geometry", "metres_per_pixel"])
        for r in rows:
            w.writerow([r["ID"], lines_to_wkt(new[r["ID"]], 2, "corner") if new[r["ID"]] else r["geometry"], r["metres_per_pixel"]])
    print(f"{len(rows)} tiles, {len(rep)} with a fitted shift, {moved} moved by the field -> {args.out}")


if __name__ == "__main__":
    main()
