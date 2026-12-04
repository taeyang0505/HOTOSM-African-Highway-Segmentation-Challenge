"""Where does APLS (vector scorer) go? Attribute the lost control-point pairs to causes.

    python -I tools/eda_apls.py --probs oof/f*.npz --post POST.yaml --data-dir DATA/zindi \
        --layout DATA/eda/layout.csv --folds DATA/zindi/folds_spatial.csv

For each direction (reference -> prediction = "recall side", prediction -> reference = "precision side")
every control-point pair that the scorer evaluates is put in one class:
  unmatched  : an end of the pair has no road of the other network within 4 m
               (split by whether that point lies within 10 m of the tile border)
  broken     : both ends snap, but the other network has no route between them
  detour     : both snap and are connected, credit below 0.9 (path length differs)
  good       : credit >= 0.9
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad import scorer_vector as sv  # noqa: E402
from hotroad.infer import load_probs  # noqa: E402
from hotroad.io import parse_lines, read_rows  # noqa: E402
from hotroad.par import worker_pool  # noqa: E402
from hotroad.postprocess import PostCfg, probs_to_lines  # noqa: E402
from hotroad.testlike import interior_tiles, read_folds, read_layout  # noqa: E402

BORDER_M = 10.0


def directed(source: sv.ScoreGraph, target: sv.ScoreGraph, size: float):
    """Counter of pair classes plus (credit, pairs) for one direction."""
    out = Counter()
    ctrl = source.control
    if len(ctrl) < 2:
        return out, 0.0, 0
    d_s = source.graph.dist_from(ctrl)[:, ctrl]
    iu, ju = np.triu_indices(len(ctrl), 1)
    ls = d_s[iu, ju]
    ok = np.isfinite(ls) & (ls >= sv.MIN_PATH_M - sv.EPS)
    iu, ju, ls = iu[ok], ju[ok], ls[ok]
    if len(ls) == 0:
        return out, 0.0, 0
    xy = source.graph.xy[ctrl]
    edge = np.minimum.reduce([xy[:, 0], xy[:, 1], size - xy[:, 0], size - xy[:, 1]]) <= BORDER_M
    graph, ids = target.snap(xy, sv.SNAP_M)
    hit = ids >= 0
    credit = np.zeros(len(ls))
    lt = np.full(len(ls), np.inf)
    if hit.any():
        where = np.nonzero(hit)[0]
        d_t = np.full((len(ctrl), len(ctrl)), np.inf)
        d_t[np.ix_(where, where)] = np.atleast_2d(graph.dist_from(ids[where]))[:, ids[where]]
        lt = d_t[iu, ju]
        fin = np.isfinite(lt)
        credit[fin] = np.maximum(0.0, 1.0 - np.abs(ls[fin] - lt[fin]) / ls[fin])
    for k in range(len(ls)):
        a, b = iu[k], ju[k]
        if not (hit[a] and hit[b]):
            miss = [p for p in (a, b) if not hit[p]]
            out["unmatched, point near border" if all(edge[p] for p in miss) else "unmatched, point inside"] += 1
        elif not np.isfinite(lt[k]):
            out["broken (no route)"] += 1
        elif credit[k] < 0.9:
            out["detour (credit < 0.9)"] += 1
            out["_detour_credit"] += credit[k]
        else:
            out["good"] += 1
    out["_ctrl"] = len(ctrl)
    out["_ctrl_unmatched_border"] = int((~hit & edge).sum())
    out["_ctrl_unmatched_inside"] = int((~hit & ~edge).sum())
    return out, float(credit.sum()), int(len(ls))


def _job(args):
    t, pred, ref, mpp = args
    size = 256 * mpp
    p = sv.clean_network([np.asarray(ln, dtype=np.float64) * mpp for ln in pred], size)
    r = sv.clean_network([np.asarray(ln, dtype=np.float64) * mpp for ln in ref], size)
    gp, gr = sv.ScoreGraph(p), sv.ScoreGraph(r)
    c1, cr1, n1 = directed(gr, gp, size)
    c2, cr2, n2 = directed(gp, gr, size)
    return t, dict(c1), cr1, n1, dict(c2), cr2, n2, bool(p), bool(r)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--workers", type=int, default=8)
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
    with worker_pool(args.workers) as pool:
        res = pool.map(_job, [(t, lines[t], labels[t], mpps[t]) for t in keep], chunksize=32)

    scored = [r for r in res if r[3] > 0]                       # tiles the scorer counts for APLS
    p1 = np.array([r[2] / r[3] for r in scored])
    p2 = np.array([(r[5] / r[6]) if r[6] else 0.0 for r in scored])
    apls = np.where((p1 > 0) & (p2 > 0), 2 * p1 * p2 / np.maximum(p1 + p2, 1e-12), 0.0)
    has_pred = np.array([r[7] for r in scored])
    print(f"{len(keep)} test-like tiles, {len(scored)} scored for APLS; mean APLS {apls.mean():.4f}")
    print(f"  recall side (reference -> prediction) mean {p1.mean():.4f}; precision side mean {p2.mean():.4f} "
          f"(on the {int(has_pred.sum())} tiles with a prediction: {p1[has_pred].mean():.4f} / {p2[has_pred].mean():.4f})")
    print(f"  if the recall side were perfect: APLS {np.where(p2 > 0, 2 * p2 / (1 + p2), 0).mean():.4f}; "
          f"if the precision side were perfect: {np.where(p1 > 0, 2 * p1 / (1 + p1), 0).mean():.4f}")
    for title, idx in (("recall side: reference control-point pairs", 1), ("precision side: predicted control-point pairs", 4)):
        # tile-normalised shares, because APLS averages tiles (not pairs)
        share = Counter()
        for r in scored:
            n = r[3] if idx == 1 else r[6]
            if not n:
                continue
            for k, v in r[idx].items():
                if not k.startswith("_"):
                    share[k] += v / n
        tiles = sum(1 for r in scored if (r[3] if idx == 1 else r[6]))
        print(f"\n{title} (average share per tile, {tiles} tiles)")
        for k, v in sorted(share.items(), key=lambda kv: -kv[1]):
            print(f"  {k:32s} {v / tiles:.3f}")
        ctrl = sum(r[idx].get("_ctrl", 0) for r in scored)
        ub = sum(r[idx].get("_ctrl_unmatched_border", 0) for r in scored)
        ui = sum(r[idx].get("_ctrl_unmatched_inside", 0) for r in scored)
        print(f"  control points: {ctrl}, unmatched near border {ub} ({100 * ub / max(ctrl, 1):.1f}%), unmatched inside {ui} ({100 * ui / max(ctrl, 1):.1f}%)")


if __name__ == "__main__":
    main()
