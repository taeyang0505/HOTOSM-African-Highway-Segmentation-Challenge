"""Use the labels of TRAIN tiles that touch a tile: where a labelled road crosses the shared edge, the road continues here.

Simulated on the validation fold: a fold-0 tile's neighbours from other folds play the role of "train tiles next to a test
tile" (their labels are known at test time; the tile's own labels are not used).
Rule ADD:  a faint-branch candidate (tools/trace_spec.py dump) is accepted when one of its ends lies within --r px of a point
           where a neighbour's label crosses the shared edge, and the normal output does not already reach that point.
Rule STUB: no candidate there -> draw a straight stub of --stub m into the tile along the neighbour road's direction.
Rule CUT:  an output line that ends on a shared edge farther than --r px from every label crossing is trimmed back --cut m
           (the neighbour's label says no road crosses there).
Reports the score on the affected tiles and overall.

    python -I tools/neighbour_labels.py --probs runs/ens_f0_BRHV_1121.npz --post configs/post_ctx_v5_ens.yaml 
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "eda_metric"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataclasses import replace  # noqa: E402

from scipy import ndimage  # noqa: E402

from hotroad.io import read_rows, to_float  # noqa: E402
from hotroad.metrics import ScoreCfg, aggregate, score_dataset  # noqa: E402
from hotroad.scorer_raster import draw_mask  # noqa: E402
from hotroad.testlike import city_weights  # noqa: E402
from trace_spec import dense  # noqa: E402
from hotroad.postprocess import PostCfg, probs_to_lines  # noqa: E402
from hotroad.testlike import read_folds, read_layout  # noqa: E402
from tile_anatomy import DATA, load_all  # noqa: E402

SIDES = {(1, 0): "right", (-1, 0): "left", (0, 1): "bottom", (0, -1): "top"}


def crossings(lines, side, band=2.0):
    """Points (in the NEIGHBOUR's own pixels) where its label lines reach the edge that faces us, with the inward direction."""
    out = []
    for ln in lines:
        p = np.asarray(ln, dtype=np.float64)
        for a, b in ((p[0], p[min(3, len(p) - 1)]), (p[-1], p[max(-4, -len(p))])):
            at = {"left": a[0] <= band, "right": a[0] >= 256 - band, "top": a[1] <= band, "bottom": a[1] >= 256 - band}[side]
            if at:
                d = a - b
                n = np.hypot(*d)
                out.append((a, d / n if n > 1e-6 else None))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--low", type=float, default=0.02)
    ap.add_argument("--r", type=float, default=10.0)
    ap.add_argument("--stub", type=float, default=12.0)
    ap.add_argument("--cut", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    labels, probs, mpps, presence, present, margin, keep, weights = load_all(args.probs, None, args.workers)
    keep = list(probs)                                   # every tile of the cache: the fold-border tiles are the ones this is about
    test_mpp = [to_float(r.get("metres_per_pixel"), 0.2953) for r in read_rows(DATA / "zindi/Test.csv", ("ID",))]
    weights, _ = city_weights({t: mpps[t] for t in keep}, test_mpp)
    post = PostCfg.from_dict(yaml.safe_load(Path(args.post).read_text()))
    sub, pres = {t: probs[t] for t in keep}, {t: presence[t] for t in keep}
    L0 = probs_to_lines(sub, mpps, post, workers=args.workers, presence=pres, margin=margin, present=present or None)
    L1 = probs_to_lines(sub, mpps, replace(post, thr_low=args.low), workers=args.workers, presence=pres, margin=margin, present=present or None)
    fold, _ = read_folds(DATA / "zindi/folds_spatial.csv")
    lay = read_layout(DATA / "eda/layout.csv", "train")
    at = {v: k for k, v in lay.items()}
    cands = {}
    for t in keep:                                       # faint branches: stretches of the hysteresis output away from the normal output
        if not L1[t]:
            continue
        om = draw_mask(L0[t], 256, 256)
        d_out = ndimage.distance_transform_edt(~om) if om.any() else np.full((256, 256), 1e3)
        for ln in L1[t]:
            pts = dense(ln, 1.0)
            if len(pts) < 3:
                continue
            ij = np.clip(pts.astype(int), 0, 255)
            far = d_out[ij[:, 1], ij[:, 0]] > 5.0
            start = None
            for k, flag in enumerate(list(far) + [False]):
                if flag and start is None:
                    start = k
                elif not flag and start is not None:
                    if k - start >= 6:
                        cands.setdefault(t, []).append(pts[start:k])
                    start = None
    add, stub, cut = {t: list(L0[t]) for t in keep}, {t: list(L0[t]) for t in keep}, {t: list(L0[t]) for t in keep}
    affected, n_cross, n_have, n_cand, n_stub, n_cut = set(), 0, 0, 0, 0, 0
    for t in keep:
        if t not in lay:
            continue
        c, x, y = lay[t]
        ends = [(ln[0], ln) for ln in L0[t]] + [(ln[-1], ln) for ln in L0[t]]
        for (dx, dy), side in SIDES.items():
            nb = at.get((c, x + dx, y + dy))
            if nb is None or fold.get(nb) == fold.get(t):          # only neighbours whose labels a test tile could know
                continue
            affected.add(t)
            # neighbour's edge that faces us is the opposite side; shift its pixels into our frame
            opp = {"right": "left", "left": "right", "top": "bottom", "bottom": "top"}[side]
            pts = [(p + np.array([dx * 256.0, dy * 256.0]), -v if v is not None else None) for p, v in crossings(labels[nb], opp)]
            n_cross += len(pts)
            for p, v in pts:
                have = any(np.hypot(*(e - p)) <= args.r for e, _ in ends)
                if have:
                    n_have += 1
                    continue
                best = None
                for path in cands.get(t, []):
                    dd = min(np.hypot(*(path[0] - p)), np.hypot(*(path[-1] - p)))
                    if dd <= args.r and (best is None or dd < best[0]):
                        best = (dd, path)
                if best is not None:
                    add[t].append(best[1]); stub[t].append(best[1]); n_cand += 1
                elif v is not None:
                    q = p + v * args.stub / mpps[t]                   # v points from the neighbour into our tile
                    seg = np.clip(np.stack([p, q]), 0, 256)
                    stub[t].append(seg); n_stub += 1
            if args.cut > 0:
                on = {"left": lambda e: e[0] <= 2, "right": lambda e: e[0] >= 254, "top": lambda e: e[1] <= 2, "bottom": lambda e: e[1] >= 254}[side]
                new = []
                for ln in cut[t]:
                    ln = np.asarray(ln, np.float64)
                    for end in (0, -1):
                        if len(ln) < 2:
                            break
                        e = ln[end]
                        if on(e) and all(np.hypot(*(e - p)) > args.r for p, _ in pts):
                            seg = np.hypot(*np.diff(ln, axis=0).T)
                            s = np.r_[0, np.cumsum(seg)] if end == 0 else np.r_[0, np.cumsum(seg[::-1])]
                            k = int(np.searchsorted(s, args.cut / mpps[t]))
                            ln = ln[k:] if end == 0 else ln[:len(ln) - k]
                            n_cut += 1
                    if len(ln) >= 2:
                        new.append(ln)
                cut[t] = new
    print(f"tiles {len(keep)}, with a labelled neighbour from another fold {len(affected)}; label crossings on shared edges {n_cross}: "
          f"output already there {n_have}, candidate accepted {n_cand}, stub drawn {n_stub}; ends trimmed {n_cut}")
    refs = {t: labels[t] for t in keep}
    cfg = ScoreCfg(profile="lb")
    aff = [t for t in keep if t in affected]

    def score(lines, ids):
        _, tiles = score_dataset({t: lines[t] for t in ids}, {t: refs[t] for t in ids}, mpps, cfg=cfg, workers=args.workers, return_tiles=True)
        return aggregate([tiles[t] for t in ids], cfg, [weights[t] for t in ids])

    for name, lines in (("normal output", L0), ("+ candidates at label crossings", add), ("+ candidates, else stubs", stub)) + ((("trim ends without a crossing", cut),) if args.cut > 0 else ()):
        a, b = score(lines, aff), score(lines, keep)
        print(f"{name:32s} affected tiles {a['score']:.4f} (F1 {a['f1']:.4f} APLS {a['apls']:.4f} TOPO {a['topo']:.4f})   all tiles {b['score']:.4f}", flush=True)


if __name__ == "__main__":
    main()
