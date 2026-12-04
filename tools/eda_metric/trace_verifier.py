"""Which faint traces are real? A second-stage check of candidate road pieces the first stage did not draw.

    python -I tools/eda_metric/trace_verifier.py --ens ENS.npz --models A.npz B.npz ... --post configs/post_ctx_v4.yaml

Candidates: skeleton pieces of the area where the mean wide-band probability of the models is >= --low, farther than 4 m from
every line the pipeline already outputs, at least --min-len metres long. A candidate is "real" when at least half of it lies
within 4 m of a label line. Features (all label-free): length, straightness, probabilities along the piece (ensemble, per model),
how many models see it, whether its ends touch an output line or the tile border, what the tile looks like to the model.
A boosted-tree classifier is trained with spatial-group cross-validation; then the pieces it accepts are added to the output
and the leaderboard-style score is computed (pieces are added as they are: no smoothing, joined to a line end if within 6 px).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy import ndimage
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hotroad.infer import load_probs  # noqa: E402
from hotroad.metrics import ScoreCfg, aggregate, score_dataset  # noqa: E402
from hotroad.postprocess import PostCfg, probs_to_lines  # noqa: E402
from hotroad.scorer_raster import draw_mask  # noqa: E402
from hotroad.skeleton import skeleton_graph, thin  # noqa: E402
from tile_anatomy import DATA, load_all  # noqa: E402


def along(img, path):
    ij = np.clip(np.round(path - 0.5).astype(int), 0, 255)
    return img[ij[:, 1], ij[:, 0]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ens", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--low", type=float, default=0.05)
    ap.add_argument("--min-len", type=float, default=5.0)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    labels, probs, mpps, presence, present, margin, keep, weights = load_all([args.ens], args.post, args.workers)
    post = PostCfg.from_dict(yaml.safe_load(Path(args.post).read_text()))
    out = probs_to_lines({t: probs[t] for t in keep}, mpps, post, workers=args.workers, presence={t: presence[t] for t in keep},
                         margin=margin, present=present or None)
    m = margin
    crop = lambda a: a[:, m:m + 256, m:m + 256].astype(np.float32) / 255.0      # noqa: E731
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
        pe = crop(probs[t])
        ps = [mo[t] for mo in models]
        wide = np.mean([p[0] for p in ps], 0)
        narrow = np.mean([p[1] for p in ps], 0)
        near = 4.0 / mpps[t]
        om = draw_mask(out[t], 256, 256)
        d_out = ndimage.distance_transform_edt(~om) if om.any() else np.full((256, 256), 1e3)
        lm = draw_mask(labels[t], 256, 256)
        d_lab = ndimage.distance_transform_edt(~lm) if lm.any() else np.full((256, 256), 1e3)
        mask = (wide >= args.low) & (d_out > near)
        if not mask.any():
            continue
        _, edges = skeleton_graph(thin(mask))
        drawn = float(om.sum()) * mpps[t]
        for _, _, path in edges:
            path = np.asarray(path, dtype=np.float64)
            seg = np.hypot(*np.diff(path, axis=0).T)
            length = float(seg.sum()) * mpps[t]
            if length < args.min_len or len(path) < 3:
                continue
            ends = [path[0], path[-1]]
            e_out = [float(along(d_out, e[None])[0]) for e in ends]
            e_border = [float(min(e[0], e[1], 256 - e[0], 256 - e[1])) for e in ends]
            per_w = np.array([along(p[0], path).mean() for p in ps])
            per_n = np.array([along(p[1], path).mean() for p in ps])
            f = [length, float(np.hypot(*(path[-1] - path[0]))) * mpps[t] / max(length, 1e-6),
                 float(along(wide, path).mean()), float(along(wide, path).min()), float(along(wide, path).max()),
                 float(along(narrow, path).mean()), float(along(narrow, path).max()),
                 float(along(pe[0], path).mean()), float(along(pe[1], path).mean()),
                 float((per_w >= 0.1).sum()), float((per_w >= 0.3).sum()), float(per_w.std()), float(per_w.max()), float(per_n.max()),
                 min(e_out), max(e_out), float(sum(v <= 6 for v in e_out)), min(e_border), float(sum(v <= 3 for v in e_border)),
                 float(sum((a <= 6) or (b <= 3) for a, b in zip(e_out, e_border))),
                 presence[t], drawn, float(wide.sum()) * mpps[t] ** 2, float(along(d_out, path).mean()) * mpps[t]] + per_w.tolist()
            X.append(f)
            y.append(float((along(d_lab, path) <= near).mean() >= 0.5))
            meta.append((t, path, length))
    X, y = np.array(X), np.array(y)
    g = np.array([group.get(mt[0], "x") for mt in meta])
    print(f"{len(keep)} tiles, {len(y)} candidate pieces ({sum(mt[2] for mt in meta) / 1000:.1f} km), real {100 * y.mean():.1f}% "
          f"({sum(mt[2] for mt, v in zip(meta, y) if v) / 1000:.1f} km)")
    p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=0).fit(X[tr], y[tr])
        p[te] = clf.predict_proba(X[te])[:, 1]
    print(f"cross-validated AUC {roc_auc_score(y, p):.3f}")
    for name, col in (("mean wide probability alone", 2), ("models that see it (>= 0.3) alone", 10), ("ends attached alone", 19)):
        print(f"  {name}: AUC {roc_auc_score(y, X[:, col]):.3f}")
    lens = np.array([mt[2] for mt in meta])
    print("accept above | pieces | precision (by length) | share of the real length kept")
    for thr in (0.3, 0.4, 0.5, 0.6, 0.7):
        s = p >= thr
        print(f"  {thr:.1f}        | {int(s.sum()):5d} | {100 * (lens[s] * y[s]).sum() / max(lens[s].sum(), 1e-9):5.1f}% | {100 * (lens[s] * y[s]).sum() / max((lens * y).sum(), 1e-9):5.1f}%")
    refs = {t: labels[t] for t in keep}
    cfg = ScoreCfg(profile="lb")

    def score(lines):
        _, tiles = score_dataset(lines, refs, mpps, cfg=cfg, workers=args.workers, return_tiles=True)
        return aggregate([tiles[t] for t in keep], cfg, [weights[t] for t in keep])

    def with_pieces(sel):
        new = {t: list(out[t]) for t in keep}
        for (t, path, _), ok in zip(meta, sel):
            if not ok:
                continue
            path = path.copy()
            if out[t]:
                pts = np.vstack([np.asarray(ln, dtype=np.float64) for ln in out[t]])
                for end in (0, -1):                                     # join an end to the nearest output point if close
                    d = np.hypot(*(pts - path[end]).T)
                    if d.min() <= 6.0:
                        q = pts[int(d.argmin())]
                        path = np.vstack([q, path]) if end == 0 else np.vstack([path, q])
            new[t].append(path)
        return new

    base = score(out)
    print(f"\n{'current output':44s} {base['score']:.4f}  F1 {base['f1']:.4f} ({base['precision']:.3f}/{base['recall']:.3f})  APLS {base['apls']:.4f}  TOPO {base['topo']:.4f}")
    for name, sel in [("+ every real piece (answer used)", y > 0.5)] + [(f"+ pieces the verifier accepts at {thr:.1f}", p >= thr) for thr in (0.4, 0.5, 0.6, 0.7)]:
        s = score(with_pieces(sel))
        print(f"{name:44s} {s['score']:.4f}  F1 {s['f1']:.4f} ({s['precision']:.3f}/{s['recall']:.3f})  APLS {s['apls']:.4f}  TOPO {s['topo']:.4f}  ({s['score'] - base['score']:+.4f})", flush=True)


if __name__ == "__main__":
    main()
