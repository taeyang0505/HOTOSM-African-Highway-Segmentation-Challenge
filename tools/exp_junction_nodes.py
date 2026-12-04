"""How much TOPO is lost because a label node has no predicted node next to it? Census + oracle.

    python -I tools/exp_junction_nodes.py --probs runs/oof_r1_ctxp/f*.npz --post configs/post_ctx_v4.yaml \
        --data-dir DATA/zindi --layout DATA/eda/layout.csv --folds DATA/zindi/folds_spatial.csv [--cache lines.pkl]

TOPO (hotroad/scorer_raster.py) starts a walk at every node of the label graph - junctions and line ends. The walk
only counts when a predicted *node* lies within 4 m (16 px on the leaderboard scale); otherwise every hole of that
walk is a miss, also the ones on roads that were predicted correctly. A predicted road that runs straight past a
label junction (the side road was not found) has no node there.

Census: label nodes by kind (junction / end on the tile border / end inside) and state
  alive       a predicted node within 16 px
  no node     no predicted node within 16 px, but a predicted road within --road px
  no road     nothing predicted nearby
Oracle: put a --stub px side twig on the predicted road at every "no node" label node of a kind, and score again.
This uses the labels, so it is only the ceiling for any method that finds those places itself.
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy import ndimage
from shapely.geometry import MultiLineString, Point
from shapely.ops import nearest_points

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.infer import load_probs  # noqa: E402
from hotroad.io import parse_lines, read_rows, to_float  # noqa: E402
from hotroad.metrics import ScoreCfg, aggregate, score_dataset  # noqa: E402
from hotroad.postprocess import PostCfg, probs_to_lines  # noqa: E402
from hotroad.scorer_raster import draw_mask, drop_small_fragments, mask_to_graph, points_around  # noqa: E402
from hotroad.testlike import city_weights, interior_tiles, read_folds, read_layout  # noqa: E402

MPP = 0.25          # leaderboard scale: every tile is scored as 0.25 m per pixel
HOLE_PX = 16.0      # 4 m


def load(args):
    cache = Path(args.cache) if args.cache else None
    if cache and cache.is_file():
        return pickle.loads(cache.read_bytes())
    d = Path(args.data_dir)
    labels = {r["ID"]: parse_lines(r.get("geometry")) for r in read_rows(d / "Train.csv", ("ID",))}
    test_mpp = [to_float(r.get("metres_per_pixel"), 0.2953) for r in read_rows(d / "Test.csv", ("ID",))]
    probs, mpps, pres, present, margin = {}, {}, {}, {}, 0
    for path in args.probs:
        c = load_probs(path)
        margin = int(c["margin"])
        for i, t in enumerate(c["ids"]):
            probs[t], mpps[t], pres[t] = c["probs"][i], float(c["mpp"][i]), float(c["presence"][i])
            if c["present"] is not None:
                present[t] = c["present"][i]
    inside = interior_tiles(probs, read_layout(args.layout), read_folds(args.folds)[0])
    keep = [t for t in probs if inside[t]]
    post = PostCfg.from_dict(yaml.safe_load(open(args.post)))
    pred = probs_to_lines({t: probs[t] for t in keep}, mpps, post, workers=args.workers, presence=pres, margin=margin,
                          present=present or None)
    refs = {t: labels[t] for t in keep}
    w, _ = city_weights({t: mpps[t] for t in keep}, test_mpp)
    out = {"pred": pred, "refs": refs, "mpps": {t: mpps[t] for t in keep}, "w": {t: w[t] for t in keep}}
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(pickle.dumps(out))
    return out


def graph_of(lines):
    mask = draw_mask(lines, 256, 256)
    return mask, mask_to_graph(drop_small_fragments(mask, MPP, 5.0), MPP)


def node_degrees(g):
    deg = np.zeros(g.n, dtype=int)
    for u, v, _ in g.edges:
        deg[u] += 1
        deg[v] += 1
    return deg


def kind_of(xy_px, deg):
    if deg >= 3:
        return "junction"
    x, y = xy_px
    if min(x, y, 255 - x, 255 - y) <= 2.0:
        return "border end"
    return "inner end" if deg == 1 else "other"


def stub_at(pred_lines, p, length):
    """A short twig on the predicted road at the point nearest to p, at right angles, on p's side."""
    geom = MultiLineString([np.asarray(ln, dtype=float) for ln in pred_lines if len(ln) >= 2])
    q = nearest_points(geom, Point(*p))[0]
    s = geom.project(q) if geom.geom_type == "LineString" else None
    best = None
    for ln in geom.geoms:                                    # the line that holds q, for its direction there
        dist = ln.distance(q)
        if best is None or dist < best[0]:
            best = (dist, ln)
    ln = best[1]
    s = ln.project(q)
    a, b = ln.interpolate(max(0.0, s - 2.0)), ln.interpolate(min(ln.length, s + 2.0))
    t = np.array([b.x - a.x, b.y - a.y])
    if np.hypot(*t) < 1e-6:
        return None
    t /= np.hypot(*t)
    n = np.array([-t[1], t[0]])
    side = np.array(p) - np.array([q.x, q.y])
    if float(side @ n) < 0:
        n = -n
    q0 = np.array([q.x, q.y])
    return np.clip(np.stack([q0, q0 + n * length]), 0.0, 256.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--cache", help="pickle of the predicted lines (written when missing)")
    ap.add_argument("--road", type=float, default=8.0, help="a predicted road within this many px of the label node")
    ap.add_argument("--stub", type=float, nargs="+", default=[3.0])
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    data = load(args)
    pred, refs, mpps, w = data["pred"], data["refs"], data["mpps"], data["w"]
    keep = list(pred)
    cfg = ScoreCfg(profile="lb")

    def score(lines):
        _, tiles = score_dataset(lines, refs, mpps, cfg=cfg, workers=args.workers, return_tiles=True)
        return aggregate([tiles[t] for t in keep], cfg, [w[t] for t in keep])

    # ---- census -------------------------------------------------------
    kinds = ("junction", "border end", "inner end", "other")
    states = ("alive", "no node", "no road")
    n_nodes = {(k, s): 0.0 for k in kinds for s in states}
    n_holes = {(k, s): 0.0 for k in kinds for s in states}
    todo = {t: [] for t in keep}                              # (kind, label node position in px)
    for t in keep:
        if not refs[t]:
            continue
        _, g_ref = graph_of(refs[t])
        if g_ref.n == 0:
            continue
        p_mask, g_pred = graph_of(pred[t]) if pred[t] else (np.zeros((256, 256), bool), None)
        kept = np.zeros((256, 256), bool)
        if g_pred is not None and g_pred.n:
            kept = drop_small_fragments(p_mask, MPP, 5.0)
        d_road = ndimage.distance_transform_edt(~kept) if kept.any() else np.full((256, 256), 1e9)
        deg = node_degrees(g_ref)
        for k in range(g_ref.n):
            xy = g_ref.xy[k] / MPP
            kind = kind_of(xy, deg[k])
            holes = len(points_around(g_ref, k, 60.0, 10.0))
            if g_pred is not None and g_pred.n:
                d_node = float(np.hypot(g_pred.xy[:, 0] - g_ref.xy[k, 0], g_pred.xy[:, 1] - g_ref.xy[k, 1]).min()) / MPP
            else:
                d_node = 1e9
            r, c = int(np.clip(round(xy[1]), 0, 255)), int(np.clip(round(xy[0]), 0, 255))
            state = "alive" if d_node <= HOLE_PX else "no node" if d_road[r, c] <= args.road else "no road"
            n_nodes[(kind, state)] += w[t]
            n_holes[(kind, state)] += w[t] * holes
            if state == "no node":
                todo[t].append((kind, xy))
    tot_n, tot_h = sum(n_nodes.values()), sum(n_holes.values())
    print(f"{len(keep)} tiles; label nodes = TOPO start points (city-weighted). 'holes' = check points of the walks from them")
    print(f"{'kind':12s} " + " ".join(f"{s + ' nodes':>14s} {s + ' holes':>14s}" for s in states))
    for k in kinds:
        print(f"{k:12s} " + " ".join(f"{100 * n_nodes[(k, s)] / tot_n:13.1f}% {100 * n_holes[(k, s)] / tot_h:13.1f}%" for s in states))
    print(f"{'all':12s} " + " ".join(f"{100 * sum(n_nodes[(k, s)] for k in kinds) / tot_n:13.1f}% "
                                      f"{100 * sum(n_holes[(k, s)] for k in kinds) / tot_h:13.1f}%" for s in states), flush=True)

    # ---- oracle -------------------------------------------------------
    base = score(pred)
    print(f"\n{'current':34s} {base['score']:.4f}  F1 {base['f1']:.4f}  APLS {base['apls']:.4f}  "
          f"TOPO {base['topo']:.4f} (P {base['topo_p']:.3f} / R {base['topo_r']:.3f})", flush=True)
    for length in args.stub:
        for name, use in (("junctions", ("junction",)), ("junctions + inner ends", ("junction", "inner end")),
                          ("every kind", kinds)):
            lines = {}
            for t in keep:
                extra = []
                for kind, xy in todo[t]:
                    if kind in use and pred[t]:
                        stub = stub_at(pred[t], xy, length)
                        if stub is not None:
                            extra.append(stub)
                lines[t] = list(pred[t]) + extra
            s = score(lines)
            print(f"{f'+ {length:g}px twig at {name}':34s} {s['score']:.4f}  F1 {s['f1']:.4f}  APLS {s['apls']:.4f}  "
                  f"TOPO {s['topo']:.4f} (P {s['topo_p']:.3f} / R {s['topo_r']:.3f})   ({s['score'] - base['score']:+.4f})", flush=True)


if __name__ == "__main__":
    main()
