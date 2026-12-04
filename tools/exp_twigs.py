"""Side-road starts without labels: do the twigs that prune_spurs deletes sit at label junctions?

    python -I tools/exp_twigs.py --probs runs/oof_r1_ctxp/f*.npz --post configs/post_ctx_v4.yaml --data-dir DATA/zindi \
        --layout DATA/eda/layout.csv --folds DATA/zindi/folds_spatial.csv --cache twigs.pkl \
        [--rule twig_px=3,twig_min_m=3 ...]

1. Runs the post-processing once and keeps every twig candidate (hotroad.postprocess.twig_candidates).
2. Compares the candidates with the label graph's nodes on the leaderboard scale (16 px = the 4 m TOPO reach):
     target   a label node that has a predicted road next to it but no predicted node within 16 px
              (the places the oracle of tools/exp_junction_nodes.py fills: +0.014)
   and reports how many targets have a candidate within 16 px, and how many candidates sit at a target /
   at any label node / nowhere near one, by twig length.
3. Scores each --rule (PostCfg twig_* values) by adding the chosen twig starts to the unchanged output.
"""
from __future__ import annotations

import argparse
import pickle
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_junction_nodes import HOLE_PX, MPP, graph_of, kind_of, node_degrees  # noqa: E402
from hotroad.infer import load_probs  # noqa: E402
from hotroad.io import parse_lines, read_rows, to_float  # noqa: E402
from hotroad.metrics import ScoreCfg, aggregate, score_dataset  # noqa: E402
from hotroad.par import worker_pool  # noqa: E402
from hotroad.postprocess import PostCfg, pick_twigs, prob_to_lines  # noqa: E402
from hotroad.scorer_raster import drop_small_fragments  # noqa: E402
from hotroad.testlike import city_weights, interior_tiles, read_folds, read_layout  # noqa: E402


def _job(args):
    key, prob, mpp, cfg, presence, margin, present = args
    debug = {}
    lines = prob_to_lines(prob, mpp, cfg, presence, margin, present, debug=debug)
    return key, lines, debug.get("twigs", [])


def load(args, post):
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
    jobs = [(t, probs[t], mpps[t], post, pres.get(t), margin, present.get(t)) for t in keep]
    with worker_pool(args.workers) as pool:
        done = pool.map(_job, jobs, chunksize=16)
    w, _ = city_weights({t: mpps[t] for t in keep}, test_mpp)
    out = {"pred": {t: ln for t, ln, _ in done}, "cands": {t: c for t, _, c in done}, "refs": {t: labels[t] for t in keep},
           "mpps": {t: mpps[t] for t in keep}, "w": {t: w[t] for t in keep}}
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(pickle.dumps(out))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--cache")
    ap.add_argument("--road", type=float, default=8.0)
    ap.add_argument("--rule", nargs="*", default=[], help="name=value,name=value of PostCfg twig_* settings")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    post = replace(PostCfg.from_dict(yaml.safe_load(open(args.post))), twig_px=0.0, twig_snap_px=6.0)
    data = load(args, post)
    pred, cands, refs, mpps, w = data["pred"], data["cands"], data["refs"], data["mpps"], data["w"]
    keep = list(pred)
    cfg = ScoreCfg(profile="lb")

    # ---- candidates against the label nodes ---------------------------------
    bins = [(0, 2), (2, 3), (3, 4), (4, 5), (5, 7)]
    stat = {b: np.zeros(4) for b in bins}                     # n, at a target, at any label node, at an existing predicted node
    n_target = n_target_hit = 0.0
    hit_by_len = {b: 0.0 for b in bins}
    for t in keep:
        targets, all_nodes = [], np.zeros((0, 2))
        if refs[t]:
            _, g_ref = graph_of(refs[t])
            if g_ref.n:
                p_mask, g_pred = graph_of(pred[t]) if pred[t] else (np.zeros((256, 256), bool), None)
                kept = drop_small_fragments(p_mask, MPP, 5.0) if g_pred is not None and g_pred.n else np.zeros((256, 256), bool)
                d_road = ndimage.distance_transform_edt(~kept) if kept.any() else np.full((256, 256), 1e9)
                all_nodes = g_ref.xy / MPP
                deg = node_degrees(g_ref)
                for k in range(g_ref.n):
                    xy = all_nodes[k]
                    d_node = (float(np.hypot(g_pred.xy[:, 0] - g_ref.xy[k, 0], g_pred.xy[:, 1] - g_ref.xy[k, 1]).min()) / MPP
                              if g_pred is not None and g_pred.n else 1e9)
                    r, c = int(np.clip(round(xy[1]), 0, 255)), int(np.clip(round(xy[0]), 0, 255))
                    if d_node > HOLE_PX and d_road[r, c] <= args.road and kind_of(xy, deg[k]) == "junction":
                        targets.append(xy)
        targets = np.array(targets).reshape(-1, 2)
        at = np.array([c["at"] for c in cands[t]]).reshape(-1, 2)
        inside = [bool(0 <= a[0] <= 256 and 0 <= a[1] <= 256) for a in at]
        for a, c, ok in zip(at, cands[t], inside):
            if not ok:
                continue
            b = next((b for b in bins if b[0] <= c["len_m"] < b[1]), None)
            if b is None:
                continue
            near_t = len(targets) and float(np.hypot(targets[:, 0] - a[0], targets[:, 1] - a[1]).min()) <= HOLE_PX
            near_n = len(all_nodes) and float(np.hypot(all_nodes[:, 0] - a[0], all_nodes[:, 1] - a[1]).min()) <= HOLE_PX
            stat[b] += w[t] * np.array([1.0, float(bool(near_t)), float(bool(near_n)), float(c["d_node"] < 12.0)])
        for xy in targets:
            n_target += w[t]
            close = [c for a, c, ok in zip(at, cands[t], inside) if ok and np.hypot(*(a - xy)) <= HOLE_PX]
            if close:
                n_target_hit += w[t]
                best = max(c["len_m"] for c in close)
                b = next((b for b in bins if b[0] <= best < b[1]), None)
                if b is not None:
                    hit_by_len[b] += w[t]
    print(f"{len(keep)} tiles. Targets (label junction on a predicted road, no predicted node within 16 px): {n_target:.0f} (weighted); "
          f"{100 * n_target_hit / max(n_target, 1e-9):.1f}% have a pruned twig within 16 px")
    print("pruned twigs by length:   count   at a target   at any label node   next to an existing predicted node   targets reached (longest twig)")
    for b in bins:
        n = max(stat[b][0], 1e-9)
        print(f"  {b[0]}-{b[1]} m {stat[b][0]:14.0f} {100 * stat[b][1] / n:12.1f}% {100 * stat[b][2] / n:18.1f}% {100 * stat[b][3] / n:30.1f}% "
              f"{100 * hit_by_len[b] / max(n_target, 1e-9):18.1f}%")
    sys.stdout.flush()

    # ---- rules ---------------------------------------------------------------
    def score(lines):
        _, tiles = score_dataset(lines, refs, mpps, cfg=cfg, workers=args.workers, return_tiles=True)
        return aggregate([tiles[t] for t in keep], cfg, [w[t] for t in keep])

    base = score(pred)
    print(f"\n{'current':58s} {base['score']:.4f}  F1 {base['f1']:.4f}  APLS {base['apls']:.4f}  "
          f"TOPO {base['topo']:.4f} (P {base['topo_p']:.3f} / R {base['topo_r']:.3f})", flush=True)
    for text in args.rule:
        kv = {k: float(v) for k, v in (item.split("=") for item in text.split(","))}
        rule = replace(post, **kv)
        lines, n = {}, 0
        for t in keep:
            inside = [c for c in cands[t] if 0 <= c["at"][0] <= 256 and 0 <= c["at"][1] <= 256]
            twigs = [np.clip(tw, 0.0, 256.0) for tw in pick_twigs(inside, rule)] if pred[t] else []
            n += len(twigs)
            lines[t] = list(pred[t]) + twigs
        s = score(lines)
        print(f"{text:58s} {s['score']:.4f}  F1 {s['f1']:.4f}  APLS {s['apls']:.4f}  TOPO {s['topo']:.4f} "
              f"(P {s['topo_p']:.3f} / R {s['topo_r']:.3f})  {s['score'] - base['score']:+.4f}  [{n} twigs]", flush=True)


if __name__ == "__main__":
    main()
