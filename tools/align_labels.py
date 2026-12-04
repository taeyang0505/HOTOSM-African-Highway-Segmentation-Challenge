"""Label refinement: move each training tile's centrelines onto the imagery, using out-of-fold predictions.

    python -I tools/align_labels.py --probs oof_ctx/f*.npz --post POST.yaml --data-dir DATA/zindi \
        --out DATA/zindi/Train_aligned.csv [--report DATA/eda/align_report.json]

Why: in many tiles the reference lines sit 1-4 m beside the visible road (a registration offset between the
OSM geometry and this imagery, roughly rigid within a tile). A 2 m target band drawn at such a line teaches
the network that the road itself is background. For every tile the rigid shift between the reference and the
model's out-of-fold centrelines is fitted (point-to-line ICP, tools/eda_offsets.py) and the reference is moved
by it; lines that ran into the tile border are prolonged so they still reach it.

Only the *training* targets are changed. Validation and the leaderboard keep the original lines.
Each tile's prediction comes from a model that never saw that tile (out-of-fold), so no label leaks through
the alignment.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hotroad.infer import load_probs  # noqa: E402
from hotroad.io import lines_to_wkt, parse_lines, read_rows  # noqa: E402
from hotroad.par import worker_pool  # noqa: E402
from hotroad.postprocess import PostCfg, probs_to_lines, shift_lines  # noqa: E402
from eda_offsets import fit_shift  # noqa: E402


def _job(args):
    t, pred, ref, mpp = args
    return t, fit_shift(pred, ref, mpp, reach_m=6.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True, help="out-of-fold caches covering the training tiles")
    ap.add_argument("--post", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--max-shift-m", type=float, default=4.5)
    ap.add_argument("--min-points", type=int, default=30)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report")
    args = ap.parse_args()

    d = Path(args.data_dir)
    rows = read_rows(d / "Train.csv", ("ID",))
    labels = {r["ID"]: parse_lines(r.get("geometry")) for r in rows}
    probs, mpps, presence, present, margins = {}, {}, {}, {}, set()
    for path in args.probs:
        c = load_probs(path)
        margins.add(c["margin"])
        for k, t in enumerate(c["ids"]):
            probs[t], mpps[t], presence[t] = c["probs"][k], float(c["mpp"][k]), float(c["presence"][k])
            if c["present"] is not None:
                present[t] = c["present"][k]
    margin = margins.pop()
    post = PostCfg.from_dict(yaml.safe_load(Path(args.post).read_text()))
    have = not all(np.isnan(v) for v in presence.values())
    lines = probs_to_lines(probs, mpps, post, workers=args.workers, presence=presence if have else None,
                           margin=margin, present=present or None)
    jobs = [(t, lines[t], labels[t], mpps[t]) for t in probs if lines.get(t) and labels.get(t)]
    with worker_pool(args.workers) as pool:
        fits = dict(pool.map(_job, jobs, chunksize=32))

    moved, shifts = {}, {}
    for t, f in fits.items():
        if f is None or f["n"] < args.min_points:
            continue
        o = np.array(f["o"], dtype=np.float64)                         # reference ~ prediction + o
        norm = float(np.hypot(*o))
        if norm > args.max_shift_m:
            continue
        new = shift_lines(labels[t], -o / mpps[t], 256, 256, ndigits=2)
        if not new:
            continue
        moved[t] = new
        shifts[t] = [float(o[0]), float(o[1])]
    out = Path(args.out)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["ID", "geometry", "metres_per_pixel"])
        for r in rows:
            t = r["ID"]
            geom = lines_to_wkt(moved[t], 2, "corner") if t in moved else r.get("geometry", "")
            w.writerow([t, geom, r.get("metres_per_pixel", "")])
    mag = np.array([np.hypot(*v) for v in shifts.values()])
    n_road = sum(1 for t in labels if labels[t])
    print(f"{len(rows)} tiles, {n_road} with roads; aligned {len(moved)} ({100 * len(moved) / max(n_road, 1):.0f}% of the tiles with roads); "
          f"shift quantiles (m): " + " ".join(f"{q:.0%}:{np.quantile(mag, q):.2f}" for q in (0.25, 0.5, 0.75, 0.9)))
    print(f"wrote {out}")
    if args.report:
        Path(args.report).write_text(json.dumps(shifts))


if __name__ == "__main__":
    main()
