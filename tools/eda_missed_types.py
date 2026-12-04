"""Split the missed label roads by kind and measure what each kind costs.

  gap        a missed stretch with found road on both sides (a break in a road we otherwise found)
  extension  found on one side only (we stopped early / the road goes on)
  isolated   the whole label line is missed

For every kind: share of the missed length, the model's probability along it, and the score if exactly those
stretches were added with the answer in hand (oracle). Saves per-tile runs for galleries (--save).

    python tools/eda_missed_types.py --probs runs/oof_r1_ctxp/f*.npz --post configs/post_ctx_v4.yaml --data-dir DATA/zindi \
        --layout DATA/eda/layout.csv --folds DATA/zindi/folds_spatial.csv --save eda/oof/missed_types.pkl
"""
from __future__ import annotations

import argparse
import pickle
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


def typed_runs(label, pred_mask, near_px):
    """[(kind, points (K, 2))] for the stretches of the label lines with no prediction within near_px."""
    dist = ndimage.distance_transform_edt(~pred_mask) if pred_mask.any() else np.full(pred_mask.shape, 1e9)
    out = []
    for ln in label:
        ln = np.asarray(ln, dtype=np.float64)
        seg = np.hypot(*np.diff(ln, axis=0).T)
        t = np.concatenate([[0], np.cumsum(seg)])
        if t[-1] <= 0:
            continue
        s = np.unique(np.concatenate([np.arange(0, t[-1], 1.0), [t[-1]]]))
        pts = np.stack([np.interp(s, t, ln[:, 0]), np.interp(s, t, ln[:, 1])], axis=1)
        ij = np.clip(pts.astype(int), 0, 255)
        far = dist[ij[:, 1], ij[:, 0]] > near_px
        start = None
        for k, flag in enumerate(list(far) + [False]):
            if flag and start is None:
                start = k
            elif not flag and start is not None:
                if k - start >= 2:
                    left, right = start > 0, k < len(pts)
                    kind = "gap" if (left and right) else "extension" if (left or right) else "isolated"
                    a, b = max(0, start - 1), min(len(pts), k + 1)          # one point of overlap so an added piece touches the found road
                    out.append((kind, pts[a:b]))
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
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--save")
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

    runs, stats = {}, {k: [] for k in ("gap", "extension", "isolated")}
    cw = post.channel_weights
    for t in keep:
        rr = typed_runs(refs[t], draw_mask(pred[t], 256, 256), args.near / mpps[t])
        runs[t] = rr
        p = probs[t].astype(np.float32) / 255.0
        blend = (cw[0] * p[0] + cw[1] * p[1])[margin:margin + 256, margin:margin + 256]
        wide = p[0][margin:margin + 256, margin:margin + 256]
        for kind, pts in rr:
            ij = np.clip(pts.astype(int), 0, 255)
            seg = np.hypot(*np.diff(pts, axis=0).T).sum() * mpps[t]
            pb, pw = blend[ij[:, 1], ij[:, 0]], wide[ij[:, 1], ij[:, 0]]
            stats[kind].append((seg, float(pb.mean()), float(pb.min()), float(pw.mean()), float(pw.min()), w[t]))
    total_missed = sum(s[0] * s[5] for v in stats.values() for s in v)
    print(f"{len(keep)} tiles; missed label stretches by kind (length-weighted, city-weighted):")
    for kind, v in stats.items():
        a = np.array(v)
        if not len(a):
            continue
        L = a[:, 0] * a[:, 5]
        q = lambda col, thr: float((L * (a[:, col] >= thr)).sum() / L.sum())
        print(f"  {kind:9s} n={len(a):5d}  share of missed length {L.sum() / total_missed:5.1%}  median length {np.median(a[:, 0]):5.1f} m (90%: {np.percentile(a[:, 0], 90):5.1f} m)  "
              f"| length with mean narrow-band prob >= 0.10: {q(1, 0.10):4.0%}, >= 0.20: {q(1, 0.20):4.0%}; wide-band mean >= 0.20: {q(3, 0.20):4.0%}; "
              f"weakest point of the wide band >= 0.05: {q(4, 0.05):4.0%}")
    base = score(pred)
    print(f"current                 {base['score']:.4f}  F1 {base['f1']:.4f}  APLS {base['apls']:.4f}  TOPO {base['topo']:.4f}", flush=True)
    for name, sel in (("gaps", lambda k, L: k == "gap"), ("gaps up to 15 m", lambda k, L: k == "gap" and L <= 15), ("gaps up to 30 m", lambda k, L: k == "gap" and L <= 30),
                      ("extensions", lambda k, L: k == "extension"), ("extensions up to 15 m", lambda k, L: k == "extension" and L <= 15),
                      ("isolated lines", lambda k, L: k == "isolated")):
        lines = {t: list(pred[t]) + [pts for kind, pts in runs[t] if sel(kind, np.hypot(*np.diff(pts, axis=0).T).sum() * mpps[t])] for t in keep}
        s = score(lines)
        print(f"+ {name:22s} {s['score']:.4f}  F1 {s['f1']:.4f}  APLS {s['apls']:.4f}  TOPO {s['topo']:.4f}   (+{s['score'] - base['score']:.4f})", flush=True)
    if args.save:
        pickle.dump({"runs": runs, "pred": pred, "mpp": mpps}, open(args.save, "wb"))


if __name__ == "__main__":
    main()
