"""Can a small model tell which of the lines we output have no label (false roads)? Oracle and selector.

One row per output line (= one graph edge). False = fewer than half of its pixels within 8 px of a label line."""
import pickle, sys
from pathlib import Path
import numpy as np
from scipy import ndimage
ROOT = Path("/Users/hongtaeyang/Desktop/대회/HOTOSM")
sys.path.insert(0, str(ROOT))
from hotroad.infer import load_probs
from hotroad.metrics import ScoreCfg, aggregate, score_dataset
from hotroad.scorer_raster import draw_mask
D = Path.home() / "대회_data" / "HOTOSM"


def main():
    data = pickle.loads(Path(sys.argv[1]).read_bytes())
    pred, refs, mpps, w, pres, fold_of = data["pred"], data["refs"], data["mpps"], data["w"], data["presence"], data["fold"]
    keep = list(pred)
    probs = {}
    for k in range(5):
        c = load_probs(D / "runs" / "oof_r1_ctxp" / f"f{k}.npz"); M = int(c["margin"])
        for i, t in enumerate(c["ids"]):
            if t in pred:
                probs[t] = c["probs"][i][:, M:M + 256, M:M + 256]
    rows, where = [], []
    for t in keep:
        if not pred[t]:
            continue
        ref = draw_mask(refs[t], 256, 256)
        d_ref = ndimage.distance_transform_edt(~ref) if ref.any() else np.full((256, 256), 1e9)
        pr = probs[t].astype(np.float32) / 255.0
        total = sum(np.hypot(*np.diff(np.asarray(ln, float), axis=0).T).sum() for ln in pred[t]) * mpps[t]
        for k, ln in enumerate(pred[t]):
            ln = np.asarray(ln, float)
            pm = draw_mask([ln], 256, 256)
            if not pm.any():
                continue
            length = float(np.hypot(*np.diff(ln, axis=0).T).sum()) * mpps[t]
            ends = ln[[0, -1]]
            edge = np.minimum(np.minimum(ends[:, 0], ends[:, 1]), np.minimum(256 - ends[:, 0], 256 - ends[:, 1]))
            nar, wide = pr[1][pm], pr[0][pm]
            chord = float(np.hypot(*(ln[-1] - ln[0])))
            rows.append([length, float(nar.mean()), float(np.percentile(nar, 10)), float(nar.min()), float(wide.mean()), float(np.percentile(wide, 10)),
                         pres[t], total, len(pred[t]), float((edge <= 1).sum()), chord * mpps[t] / max(length, 1e-6), mpps[t], length / max(total, 1e-6),
                         float((d_ref[pm] <= 8.0).mean()), w[t], fold_of[t], float(pm.sum())])
            where.append((t, k))
    A = np.array(rows)
    X, on, wt, fold, npx = A[:, :13], A[:, 13], A[:, 14], A[:, 15].astype(int), A[:, 16]
    false = on < 0.5
    print(f"{len(A)} output lines; false (no label along most of it): {100 * np.average(false, weights=wt):.1f}% of lines, "
          f"{100 * (wt * npx * false).sum() / (wt * npx).sum():.1f}% of drawn length")
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    names = ("len_m", "narrow mean", "narrow p10", "narrow min", "wide mean", "wide p10", "presence", "tile total m", "lines in tile", "ends on border", "straight", "mpp", "share of tile")
    for j, n in enumerate(names):
        print(f"  {n:14s} AUC {roc_auc_score(false, -X[:, j], sample_weight=wt):.3f}")
    oof = np.zeros(len(A))
    for k in sorted(set(fold)):
        tr, te = fold != k, fold == k
        m = HistGradientBoostingClassifier(max_depth=5, learning_rate=0.05, max_iter=400, l2_regularization=1.0, min_samples_leaf=30)
        oof[te] = m.fit(X[tr], false[tr], sample_weight=wt[tr] * npx[tr]).predict_proba(X[te])[:, 1]
    print(f"selector (trained on the other folds): AUC {roc_auc_score(false, oof, sample_weight=wt):.3f}, length-weighted {roc_auc_score(false, oof, sample_weight=wt * npx):.3f}")
    cfg = ScoreCfg(profile="lb")
    def score(lines):
        _, tiles = score_dataset(lines, refs, mpps, cfg=cfg, workers=6, return_tiles=True)
        return aggregate([tiles[t] for t in keep], cfg, [w[t] for t in keep])
    def without(drop):
        lines = {t: list(pred[t]) for t in keep}
        gone = {}
        for (t, k), d in zip(where, drop):
            if d:
                gone.setdefault(t, set()).add(k)
        for t, ks in gone.items():
            lines[t] = [ln for k, ln in enumerate(pred[t]) if k not in ks]
        return lines
    base = score(pred)
    def show(name, s, n):
        print(f"{name:46s} {s['score']:.4f}  F1 {s['f1']:.4f} (P {s['precision']:.3f} / R {s['recall']:.3f})  APLS {s['apls']:.4f}  TOPO {s['topo']:.4f}   {s['score'] - base['score']:+.4f}  [{n} lines]", flush=True)
    show("current", base, 0)
    show("oracle: remove every false line", score(without(false)), int(false.sum()))
    for cut in (0.5, 0.6, 0.7, 0.8, 0.9):
        d = oof >= cut
        if d.any():
            show(f"remove lines with selector >= {cut:.1f} (precision {100 * (wt[d] * false[d]).sum() / wt[d].sum():.0f}%)", score(without(d)), int(d.sum()))


if __name__ == "__main__":
    main()
