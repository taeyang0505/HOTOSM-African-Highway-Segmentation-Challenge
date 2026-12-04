"""Which roads lose their control points? (companion of tools/eda_apls.py, vector scorer)

For both directions every cleaned road gets its control points (every <= 10 m) snapped to the other
network (4 m). Roads are classed as fully matched / partly matched / not matched at all, and the
unmatched points of partly matched roads are split into "road end at the tile border", "other end"
and "middle".
"""
from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import shapely
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad import scorer_vector as sv  # noqa: E402
from hotroad.infer import load_probs  # noqa: E402
from hotroad.io import parse_lines, read_rows  # noqa: E402
from hotroad.par import worker_pool  # noqa: E402
from hotroad.postprocess import PostCfg, probs_to_lines  # noqa: E402
from hotroad.testlike import interior_tiles, read_folds, read_layout  # noqa: E402


def classify(roads, target: sv.ScoreGraph, size: float, out: Counter, tag: str) -> None:
    for road in roads:
        n = max(1, math.ceil(road.length / sv.CONTROL_M))
        pts = shapely.line_interpolate_point(road, np.arange(n + 1) * road.length / n)
        xy = np.column_stack([shapely.get_x(pts), shapely.get_y(pts)])
        _, ids = target.snap(xy, sv.SNAP_M)
        hit = ids >= 0
        on_border = np.minimum.reduce([xy[:, 0], xy[:, 1], size - xy[:, 0], size - xy[:, 1]]) <= 0.35
        out[f"{tag} roads"] += 1
        out[f"{tag} points"] += len(hit)
        out[f"{tag} length"] += road.length
        if hit.all():
            out[f"{tag} roads fully matched"] += 1
        elif not hit.any():
            out[f"{tag} roads not matched at all"] += 1
            out[f"{tag} points on roads not matched at all"] += len(hit)
            out[f"{tag} length of roads not matched at all"] += road.length
            bucket = "<15 m" if road.length < 15 else "15-30 m" if road.length < 30 else "30-60 m" if road.length < 60 else ">=60 m"
            out[f"{tag} unmatched road {bucket}"] += 1
            out[f"{tag} unmatched road {bucket} points"] += len(hit)
            if on_border[0] or on_border[-1]:
                out[f"{tag} unmatched roads touching the border"] += 1
        else:
            out[f"{tag} roads partly matched"] += 1
            for k in np.nonzero(~hit)[0]:
                if k in (0, n):
                    out[f"{tag} partly: unmatched end on the tile border" if on_border[k] else f"{tag} partly: unmatched end inside"] += 1
                else:
                    out[f"{tag} partly: unmatched middle point"] += 1
            # how far is an unmatched border end from the other network?
            for k in (0, n):
                if not hit[k] and on_border[k] and not target.empty:
                    _, _, dist, _ = target.graph.project(xy[k:k + 1])
                    b = "4-6 m" if dist[0] < 6 else "6-10 m" if dist[0] < 10 else "10-20 m" if dist[0] < 20 else ">=20 m"
                    out[f"{tag} partly: border end, other network {b} away"] += 1


def _job(args):
    t, pred, ref, mpp = args
    size = 256 * mpp
    p = sv.clean_network([np.asarray(ln, dtype=np.float64) * mpp for ln in pred], size)
    r = sv.clean_network([np.asarray(ln, dtype=np.float64) * mpp for ln in ref], size)
    out = Counter()
    if r:
        classify(r, sv.ScoreGraph(p), size, out, "ref")
    if p and r:                      # a tile with an empty reference is not scored for APLS
        classify(p, sv.ScoreGraph(r), size, out, "pred")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    d = Path(args.data_dir)
    labels = {r["ID"]: parse_lines(r.get("geometry")) for r in read_rows(d / "Train.csv", ("ID",))}
    probs, mpps, presence = {}, {}, {}
    for path in args.probs:
        cache = load_probs(path)
        for k, tile in enumerate(cache["ids"]):
            probs[tile], mpps[tile], presence[tile] = cache["probs"][k], float(cache["mpp"][k]), float(cache["presence"][k])
    fold, _ = read_folds(args.folds)
    inside = interior_tiles(probs, read_layout(args.layout), fold)
    keep = [t for t in probs if inside[t]]
    post = PostCfg.from_dict(yaml.safe_load(Path(args.post).read_text()))
    lines = probs_to_lines({t: probs[t] for t in keep}, mpps, post, workers=args.workers, presence=presence)
    total = Counter()
    with worker_pool(args.workers) as pool:
        for c in pool.map(_job, [(t, lines[t], labels[t], mpps[t]) for t in keep], chunksize=32):
            total.update(c)
    for k in sorted(total):
        v = total[k]
        print(f"{k:60s} {v:10.0f}")


if __name__ == "__main__":
    main()
