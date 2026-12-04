"""Why is TOPO recall low? (raster scorer) Follow every reference seed.

    python -I tools/eda_topo.py --probs oof/f*.npz --post POST.yaml --data-dir DATA/zindi \
        --layout DATA/eda/layout.csv --folds DATA/zindi/folds_spatial.csv

TOPO seeds are the nodes of the reference raster graph (line ends, junctions). A seed only counts
if the *nearest predicted node* lies within 4 m; otherwise all its holes are false negatives.
For each seed this prints: its kind, whether it is alive, and if dead whether a predicted road
passes within 4 m anyway (then only a node is missing there) or no road is near.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad import scorer_raster as sr  # noqa: E402
from hotroad.infer import load_probs  # noqa: E402
from hotroad.io import parse_lines, read_rows  # noqa: E402
from hotroad.par import worker_pool  # noqa: E402
from hotroad.postprocess import PostCfg, probs_to_lines  # noqa: E402
from hotroad.testlike import interior_tiles, read_folds, read_layout  # noqa: E402

RADIUS, INTERVAL, HOLE, FRAG = 60.0, 10.0, 4.0, 5.0


def _job(args):
    t, pred_lines, ref_lines, mpp = args
    h = w = 256
    pm, rm = sr.draw_mask(pred_lines, h, w), sr.draw_mask(ref_lines, h, w)
    g_ref = sr.mask_to_graph(sr.drop_small_fragments(rm, mpp, FRAG), mpp)
    pm2 = sr.drop_small_fragments(pm, mpp, FRAG)
    g_pred = sr.mask_to_graph(pm2, mpp)
    out = Counter()
    if g_ref.n == 0:
        out["tiles without reference nodes"] += 1
        out["predicted nodes on such tiles"] += g_pred.n
        return out
    deg = np.zeros(g_ref.n, dtype=int)
    for u, v, _ in g_ref.edges:
        deg[u] += 1
        deg[v] += 1
    dist_to_pred_px = ndimage.distance_transform_edt(~pm2) if pm2.any() else np.full((h, w), 1e9)
    size_m = 256 * mpp
    out["tiles"] += 1
    out["ref nodes"] += g_ref.n
    out["pred nodes"] += g_pred.n
    for seed in range(g_ref.n):
        x, y = g_ref.xy[seed]
        border = min(x, y, size_m - mpp - x, size_m - mpp - y) <= 1.5 * mpp
        kind = ("end at tile border" if border else "dead end inside") if deg[seed] <= 1 else \
               ("junction" if deg[seed] >= 3 else "other (degree 2)")
        holes = sr.points_around(g_ref, seed, RADIUS, INTERVAL)
        out[f"seeds: {kind}"] += 1
        out[f"holes: {kind}"] += len(holes)
        out["holes: all"] += len(holes)
        alive = False
        if g_pred.n:
            d = np.hypot(g_pred.xy[:, 0] - x, g_pred.xy[:, 1] - y)
            origin = int(d.argmin())
            alive = d[origin] <= HOLE
        if alive:
            marbles = sr.points_around(g_pred, origin, RADIUS, INTERVAL)
            free = np.ones(len(holes), dtype=bool)
            hit = 0
            for m in marbles:
                dd = np.hypot(holes[:, 0] - m[0], holes[:, 1] - m[1])
                dd[~free] = np.inf
                k = int(dd.argmin()) if len(dd) else -1
                if k >= 0 and dd[k] <= HOLE:
                    free[k] = False
                    hit += 1
            out[f"alive seeds: {kind}"] += 1
            out[f"alive holes: {kind}"] += len(holes)
            out[f"alive hits: {kind}"] += hit
            out[f"alive marbles: {kind}"] += len(marbles)
            out["hits: all"] += hit
            out["marbles: all"] += len(marbles)
        else:
            r, c = int(round(y / mpp)), int(round(x / mpp))
            near_road = dist_to_pred_px[min(max(r, 0), h - 1), min(max(c, 0), w - 1)] * mpp <= HOLE
            why = "a predicted road is within 4 m but no node" if near_road else "no predicted road within 4 m"
            out[f"dead seeds: {kind}: {why}"] += 1
            out[f"dead holes: {kind}: {why}"] += len(holes)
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
    probs, mpps, presence, present, margins = {}, {}, {}, {}, set()
    for path in args.probs:
        cache = load_probs(path)
        margins.add(cache["margin"])
        for k, tile in enumerate(cache["ids"]):
            probs[tile], mpps[tile], presence[tile] = cache["probs"][k], float(cache["mpp"][k]), float(cache["presence"][k])
            if cache["present"] is not None:
                present[tile] = cache["present"][k]
    margin = margins.pop()
    fold, _ = read_folds(args.folds)
    inside = interior_tiles(probs, read_layout(args.layout), fold)
    keep = [t for t in probs if inside[t]]
    post = PostCfg.from_dict(yaml.safe_load(Path(args.post).read_text()))
    have = not all(np.isnan(presence[t]) for t in keep)
    lines = probs_to_lines({t: probs[t] for t in keep}, mpps, post, workers=args.workers, presence=presence if have else None,
                           margin=margin, present=present or None)
    total = Counter()
    with worker_pool(args.workers) as pool:
        for c in pool.map(_job, [(t, lines[t], labels[t], mpps[t]) for t in keep], chunksize=32):
            total.update(c)
    holes = total["holes: all"]
    print(f"{total['tiles']} tiles with reference nodes; {total['ref nodes']} reference nodes, {total['pred nodes']} predicted nodes")
    print(f"TOPO recall {total['hits: all'] / max(holes, 1):.3f}, precision {total['hits: all'] / max(total['marbles: all'], 1):.3f}")
    print("\n| seed kind | seeds | share of all holes | alive seeds | recall on alive seeds | precision on alive seeds |")
    print("|---|---|---|---|---|---|")
    for kind in ("end at tile border", "junction", "dead end inside", "other (degree 2)"):
        n = total[f"seeds: {kind}"]
        if not n:
            continue
        a = total[f"alive seeds: {kind}"]
        print(f"| {kind} | {n} | {total[f'holes: {kind}'] / holes:.3f} | {a / n:.3f} | "
              f"{total[f'alive hits: {kind}'] / max(total[f'alive holes: {kind}'], 1):.3f} | "
              f"{total[f'alive hits: {kind}'] / max(total[f'alive marbles: {kind}'], 1):.3f} |")
    print("\nwhere the holes go (share of all holes):")
    alive_h = sum(v for k, v in total.items() if k.startswith("alive holes:"))
    print(f"  on alive seeds, matched      {total['hits: all'] / holes:.3f}")
    print(f"  on alive seeds, not matched  {(alive_h - total['hits: all']) / holes:.3f}")
    for k in sorted(total):
        if k.startswith("dead holes:"):
            print(f"  {k[12:]:70s} {total[k] / holes:.3f}")
    print(f"\ntiles without reference nodes: {total['tiles without reference nodes']} (predicted nodes there: {total['predicted nodes on such tiles']})")


if __name__ == "__main__":
    main()
