"""Faint traces, second attempt: candidates are taken from a low-threshold road graph and stay attached to the network.

    python -I tools/eda_metric/trace_verifier2.py --ens ENS.npz --models A.npz B.npz ... --post configs/post_ctx_v4.yaml [--low 0.1]

The first attempt (trace_verifier.py) cut a 4 m strip around the output lines before thinning the wide band, so every candidate
ended 17-26 px away from the network, was never joined to it (join distance 6 px) and its "attached" features were constant.
Here:
  L0 = the normal output.  L1 = the same pipeline with hysteresis: weak pixels (>= --low) that are connected to strong ones are kept,
       so the extra branches come out of the usual graph code (smoothed, pruned, extended to the border).
  candidates = stretches of L1 farther than --far px from L0; each end that lies within --join px of L0 is tied to the nearest
       point of L0 (a point inside a segment, not only a vertex).
A candidate is real when at least half of it lies within 4 m of a label line. Reported: all candidates added, only the real ones
added (answer used), and the ones a cross-validated classifier accepts.
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml
from scipy import ndimage
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hotroad.infer import load_probs  # noqa: E402
from hotroad.metrics import ScoreCfg, aggregate, score_dataset  # noqa: E402
from hotroad.postprocess import PostCfg, probs_to_lines  # noqa: E402
from hotroad.scorer_raster import draw_mask  # noqa: E402
from tile_anatomy import DATA, load_all  # noqa: E402


def dense(line, step=1.0):
    p = np.asarray(line, dtype=np.float64)
    seg = np.hypot(*np.diff(p, axis=0).T)
    t = np.r_[0.0, np.cumsum(seg)]
    if t[-1] <= 0:
        return p[:1]
    s = np.unique(np.r_[np.arange(0.0, t[-1], step), t[-1]])
    return np.stack([np.interp(s, t, p[:, 0]), np.interp(s, t, p[:, 1])], axis=1)


def along(img, pts):
    ij = np.clip(pts.astype(int), 0, 255)
    return img[ij[:, 1], ij[:, 0]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ens", required=True)
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--post", required=True)
    ap.add_argument("--low", type=float, default=0.1)
    ap.add_argument("--far", type=float, default=5.0)
    ap.add_argument("--join", type=float, default=10.0)
    ap.add_argument("--min-len", type=float, default=4.0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    labels, probs, mpps, presence, present, margin, keep, weights = load_all([args.ens], args.post, args.workers)
    post = PostCfg.from_dict(yaml.safe_load(Path(args.post).read_text()))
    sub, pres = {t: probs[t] for t in keep}, {t: presence[t] for t in keep}
    L0 = probs_to_lines(sub, mpps, post, workers=args.workers, presence=pres, margin=margin, present=present or None)
    L1 = probs_to_lines(sub, mpps, replace(post, thr_low=args.low), workers=args.workers, presence=pres, margin=margin, present=present or None)
    m = margin
    models = []
    for path in args.models:
        c = load_probs(path)
        idx = {t: i for i, t in enumerate(c["ids"])}
        mm = int(c["margin"])
        models.append({t: c["probs"][idx[t]][:, mm:mm + 256, mm:mm + 256].astype(np.float32) / 255.0 for t in keep})
        del c
    group = {r["ID"]: r["group"] for r in csv.DictReader(open(DATA / "zindi/folds_spatial.csv"))}
    X, y, meta = [], [], []
    for t in keep:
        if not L1[t]:
            continue
        pe = probs[t][:, m:m + 256, m:m + 256].astype(np.float32) / 255.0
        near = 4.0 / mpps[t]
        om = draw_mask(L0[t], 256, 256)
        d_out = ndimage.distance_transform_edt(~om) if om.any() else np.full((256, 256), 1e3)
        lm = draw_mask(labels[t], 256, 256)
        d_lab = ndimage.distance_transform_edt(~lm) if lm.any() else np.full((256, 256), 1e3)
        base_pts = np.vstack([dense(ln, 0.5) for ln in L0[t]]) if L0[t] else np.zeros((0, 2))
        tree = cKDTree(base_pts) if len(base_pts) else None
        drawn = float(om.sum()) * mpps[t]
        for ln in L1[t]:
            pts = dense(ln, 1.0)
            if len(pts) < 3:
                continue
            far = along(d_out, pts) > args.far
            start = None
            for k, flag in enumerate(list(far) + [False]):
                if flag and start is None:
                    start = k
                elif not flag and start is not None:
                    run = pts[start:k]
                    start = None
                    length = float(np.hypot(*np.diff(run, axis=0).T).sum()) * mpps[t]
                    if length < args.min_len:
                        continue
                    path, joined = run.copy(), 0
                    if tree is not None:
                        for end in (0, -1):                       # tie the end to the nearest point of the normal output
                            d, j = tree.query(run[end])
                            if d <= args.join:
                                q = base_pts[j]
                                path = np.vstack([q, path]) if end == 0 else np.vstack([path, q])
                                joined += 1
                    e_border = [float(min(e[0], e[1], 256 - e[0], 256 - e[1])) for e in (run[0], run[-1])]
                    w_, n_ = along(pe[0], run), along(pe[1], run)
                    per_w = np.array([along(mo[t][0], run).mean() for mo in models]) if models else np.zeros(1)
                    per_n = np.array([along(mo[t][1], run).mean() for mo in models]) if models else np.zeros(1)
                    f = [length, float(np.hypot(*(run[-1] - run[0]))) * mpps[t] / max(length, 1e-6), float(w_.mean()), float(w_.min()), float(np.percentile(w_, 25)),
                         float(n_.mean()), float(n_.min()), float(n_.max()), float(np.percentile(n_, 25)),
                         float(joined), float(sum(v <= 3 for v in e_border)), float(joined + sum(v <= 3 for v in e_border)),
                         float((per_w >= 0.3).sum()), float((per_n >= 0.2).sum()), float(per_w.std()), float(per_w.min()), float(per_n.min()), float(per_n.max()),
                         drawn, float(pe[1].sum()) * mpps[t] ** 2, float(along(d_out, run).mean()) * mpps[t], float(along(d_out, run).max()) * mpps[t]]
                    X.append(f + per_n.tolist())
                    y.append(float((along(d_lab, run) <= near).mean() >= 0.5))
                    meta.append((t, path, length, joined))
    X, y = np.array(X), np.array(y)
    lens = np.array([mt[2] for mt in meta])
    j = np.array([mt[3] for mt in meta])
    print(f"hysteresis threshold {args.low}: {len(y)} candidate stretches, {lens.sum() / 1000:.1f} km, real {100 * (lens * y).sum() / lens.sum():.1f}% of the length; "
          f"ends tied to the network: none {100 * (j == 0).mean():.0f}%, one {100 * (j == 1).mean():.0f}%, both {100 * (j == 2).mean():.0f}%")
    g = np.array([group.get(mt[0], "x") for mt in meta])
    p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=0).fit(X[tr], y[tr])
        p[te] = clf.predict_proba(X[te])[:, 1]
    print(f"verifier, cross-validated AUC {roc_auc_score(y, p):.3f}  (single features: narrow mean {roc_auc_score(y, X[:, 5]):.3f}, narrow min {roc_auc_score(y, X[:, 6]):.3f}, "
          f"wide mean {roc_auc_score(y, X[:, 2]):.3f}, length {roc_auc_score(y, X[:, 0]):.3f}, ends tied {roc_auc_score(y, X[:, 11]):.3f}, models seeing it {roc_auc_score(y, X[:, 13]):.3f})")
    for thr in (0.3, 0.4, 0.5, 0.6, 0.7):
        s = p >= thr
        print(f"  accept >= {thr:.1f}: {int(s.sum()):5d} stretches, precision by length {100 * (lens[s] * y[s]).sum() / max(lens[s].sum(), 1e-9):5.1f}%, real length kept {100 * (lens[s] * y[s]).sum() / max((lens * y).sum(), 1e-9):5.1f}%")
    refs = {t: labels[t] for t in keep}
    cfg = ScoreCfg(profile="lb")

    def score(lines):
        _, tiles = score_dataset(lines, refs, mpps, cfg=cfg, workers=args.workers, return_tiles=True)
        return aggregate([tiles[t] for t in keep], cfg, [weights[t] for t in keep])

    def with_paths(sel):
        new = {t: list(L0[t]) for t in keep}
        for (t, path, _, _), ok in zip(meta, sel):
            if ok:
                new[t].append(path)
        return new

    base = score(L0)
    rows = [("normal output", L0), (f"hysteresis output as it is (threshold {args.low})", L1), ("normal + every candidate", with_paths(np.ones(len(y), bool))),
            ("normal + real candidates (answer used)", with_paths(y > 0.5))] + [(f"normal + verifier >= {thr:.1f}", with_paths(p >= thr)) for thr in (0.4, 0.5, 0.6, 0.7)]
    for name, lines in rows:
        s = score(lines)
        print(f"{name:48s} {s['score']:.4f}  F1 {s['f1']:.4f} ({s['precision']:.3f}/{s['recall']:.3f})  APLS {s['apls']:.4f}  TOPO {s['topo']:.4f} ({s['topo_p']:.3f}/{s['topo_r']:.3f})  ({s['score'] - base['score']:+.4f})", flush=True)


if __name__ == "__main__":
    main()
