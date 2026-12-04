"""How much score does each kind of error cost? Fix one kind with the answer in hand and score again.

    python tools/oracle_budget.py --probs runs/oof_r1_ctxp/f*.npz --post configs/post_ctx_v4.yaml ...
Kinds (a point of a line is "near" the other line when it lies within --near metres of it):
  false     predicted road with no label nearby            -> removed
  missed    labelled road with no prediction nearby        -> added (the label's own geometry)
  position  predicted road near a label                    -> replaced by that stretch of the label
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.infer import load_probs  # noqa: E402
from hotroad.io import parse_lines, read_rows, to_float  # noqa: E402
from hotroad.metrics import ScoreCfg, aggregate, score_dataset  # noqa: E402
from hotroad.postprocess import PostCfg, probs_to_lines  # noqa: E402
from hotroad.scorer_raster import draw_mask  # noqa: E402
from hotroad.testlike import city_weights, interior_tiles, read_folds, read_layout  # noqa: E402


def runs(lines, other, near_px, keep_near: bool):
    """Stretches of `lines` whose points are near (or not near) the raster `other`."""
    dist = ndimage.distance_transform_edt(~other) if other.any() else np.full(other.shape, 1e9)
    out = []
    for ln in lines:
        ln = np.asarray(ln, dtype=np.float64)
        seg = np.hypot(*np.diff(ln, axis=0).T)
        t = np.concatenate([[0], np.cumsum(seg)])
        if t[-1] <= 0:
            continue
        s = np.unique(np.concatenate([np.arange(0, t[-1], 1.0), [t[-1]]]))
        pts = np.stack([np.interp(s, t, ln[:, 0]), np.interp(s, t, ln[:, 1])], axis=1)
        ij = np.clip(pts.astype(int), 0, 255)
        ok = (dist[ij[:, 1], ij[:, 0]] <= near_px) == keep_near
        start = None
        for k, flag in enumerate(list(ok) + [False]):
            if flag and start is None:
                start = k
            elif not flag and start is not None:
                if k - start >= 2:
                    out.append(pts[start:k])
                start = None
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--near", type=float, default=4.0)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    d = Path(args.data_dir)
    labels = {r["ID"]: parse_lines(r.get("geometry")) for r in read_rows(d / "Train.csv", ("ID",))}
    test_mpp = [to_float(r.get("metres_per_pixel"), 0.2953) for r in read_rows(d / "Test.csv", ("ID",))]
    probs, mpps, pres, margin = {}, {}, {}, 0
    for path in args.probs:
        c = load_probs(path); margin = int(c["margin"])
        for i, t in enumerate(c["ids"]):
            probs[t], mpps[t], pres[t] = c["probs"][i], float(c["mpp"][i]), float(c["presence"][i])
    inside = interior_tiles(probs, read_layout(args.layout), read_folds(args.folds)[0])
    keep = [t for t in probs if inside[t]]
    post = PostCfg.from_dict(yaml.safe_load(open(args.post)))
    pred = probs_to_lines({t: probs[t] for t in keep}, mpps, post, workers=args.workers, presence=pres, margin=margin)
    refs = {t: labels[t] for t in keep}
    w, _ = city_weights({t: mpps[t] for t in keep}, test_mpp)
    cfg = ScoreCfg(profile="lb")

    def score(lines):
        _, tiles = score_dataset(lines, refs, mpps, cfg=cfg, workers=args.workers, return_tiles=True)
        order = list(tiles)
        return aggregate([tiles[t] for t in order], cfg, [w[t] for t in order])

    variants = {k: {} for k in ("no_false", "add_missed", "position", "no_false+add_missed", "all three")}
    for t in keep:
        near = args.near / mpps[t]
        lm, pm = draw_mask(refs[t], 256, 256), draw_mask(pred[t], 256, 256)
        p_true, p_false = runs(pred[t], lm, near, True), runs(pred[t], lm, near, False)
        l_found, l_missed = runs(refs[t], pm, near, True), runs(refs[t], pm, near, False)
        variants["no_false"][t] = p_true
        variants["add_missed"][t] = list(pred[t]) + l_missed
        variants["position"][t] = l_found + p_false
        variants["no_false+add_missed"][t] = p_true + l_missed
        variants["all three"][t] = l_found + l_missed
    base = score(pred)
    print(f"{'current':22s} {base['score']:.4f}  F1 {base['f1']:.4f}  APLS {base['apls']:.4f}  TOPO {base['topo']:.4f}", flush=True)
    for name, lines in variants.items():
        s = score(lines)
        print(f"{name:22s} {s['score']:.4f}  F1 {s['f1']:.4f}  APLS {s['apls']:.4f}  TOPO {s['topo']:.4f}   (+{s['score'] - base['score']:.4f})", flush=True)
    s = score(refs)
    print(f"{'the label itself':22s} {s['score']:.4f}")


if __name__ == "__main__":
    main()
