"""Validation folds that imitate the leaderboard: the test tiles come from unseen regions.

    python tools/make_folds.py --data-dir /path/to/zindi --out /path/to/zindi/folds_city.csv

mode "city" (default): tiles are grouped by the latitude implied by metres-per-pixel
(zoom-19 tiles: mpp = 0.298582 * cos(latitude)), which separates the three training
cities; fold k holds out city k entirely (leave-one-city-out).
mode "blocks": K folds of contiguous ID blocks, as a weaker fallback against neighbour leakage.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.io import read_rows, to_float  # noqa: E402

Z19_EQUATOR = 156543.03392804097 / 2 ** 19


def city_groups(mpp: np.ndarray, gap_deg: float) -> np.ndarray:
    """Cluster tiles by implied latitude: a new group starts wherever sorted latitudes jump by > gap_deg."""
    lat = np.degrees(np.arccos(np.clip(mpp / Z19_EQUATOR, -1, 1)))
    order = np.argsort(lat)
    group = np.zeros(len(mpp), dtype=np.int64)
    current = 0
    for prev, idx in zip(order[:-1], order[1:]):
        if lat[idx] - lat[prev] > gap_deg:
            current += 1
        group[idx] = current
    return group


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--csv", default="Train.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="city", choices=["city", "blocks"])
    ap.add_argument("--gap-deg", type=float, default=1.5)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--block", type=int, default=64)
    args = ap.parse_args()

    rows = read_rows(Path(args.data_dir) / args.csv, ("ID",))
    ids = [r["ID"] for r in rows]
    if args.mode == "city":
        mpp = np.array([to_float(r.get("metres_per_pixel")) for r in rows])
        if not np.isfinite(mpp).all():
            raise SystemExit("metres_per_pixel is missing for some rows; use --mode blocks")
        group = city_groups(mpp, args.gap_deg)
        if group.max() == 0:
            raise SystemExit("only one latitude band found; use --mode blocks")
        fold = group.copy()
    else:
        order = np.argsort(ids)
        group = np.zeros(len(ids), dtype=np.int64)
        group[order] = np.arange(len(ids)) // args.block
        fold = group % args.k
    with Path(args.out).open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["ID", "fold", "group"])
        writer.writerows(zip(ids, fold.tolist(), group.tolist()))
    print(f"wrote {args.out}: tiles per fold {dict(sorted(Counter(fold.tolist()).items()))}")
    if args.mode == "city":
        for g in sorted(set(group.tolist())):
            m = mpp[group == g]
            print(f"  fold {g}: {len(m)} tiles, mpp {m.min():.4f}..{m.max():.4f}, "
                  f"|lat| ~ {np.degrees(np.arccos(np.clip(np.median(m) / Z19_EQUATOR, -1, 1))):.1f} deg")


if __name__ == "__main__":
    main()
