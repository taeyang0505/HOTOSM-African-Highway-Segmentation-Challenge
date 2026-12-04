"""Can "this tile has mapped paths the model does not draw" be told from the tile itself, from its surroundings, or only from the neighbours' labels?

    python -I tools/eda_metric/mappedness.py

Per out-of-fold tile: missed = labelled length with no predicted line within 4 m, false = drawn length with no label within 4 m.
Targets: missed >= 30 m ("unpredicted mapped paths"), false >= 30 m ("drawn but unmapped"). Predictors, each cross-validated by spatial fold:
  A  what the model already says (presence, drawn length)
  B  A + the tile's own encoder features (tools/hard_types.py descriptors, 32 principal axes)
  C  B + the mean features of the 8 neighbours        (visual context ~225 m)
  D  C + the mean features of the 24 neighbours       (~375 m)
  E  A + the neighbours' own missed / false / label length (their labels: not available for test tiles - an upper bound for "it is regional")
"""
from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hotroad.dataset import load_rows  # noqa: E402
from hotroad.scorer_raster import draw_mask  # noqa: E402
from hotroad.testlike import read_folds, read_layout  # noqa: E402

D = Path(os.path.expanduser("~/대회_data/HOTOSM"))


def main() -> None:
    oof = pickle.loads((D / "eda/oof/lines_r1_v4.pkl").read_bytes())
    pred, refs, mpps = oof["pred"], oof["refs"], oof["mpps"]
    rows = [r for r in load_rows(str(D / "zindi"), "Train.csv", "images", "corner", 0.2953) if r["id"] in pred]
    ids = [r["id"] for r in rows]
    emb = np.load(D / "eda/hard_types_emb.npy")
    assert len(emb) == len(ids)
    z = PCA(32, random_state=0).fit_transform((emb - emb.mean(0)) / (emb.std(0) + 1e-6))
    stat = np.zeros((len(ids), 4))
    for i, t in enumerate(ids):
        rm, pm = draw_mask(refs[t], 256, 256), draw_mask(pred[t], 256, 256)
        near = 4.0 / mpps[t]
        missed = rm.sum() if not pm.any() else (ndimage.distance_transform_edt(~pm)[rm] > near).sum()
        false = pm.sum() if not rm.any() else (ndimage.distance_transform_edt(~rm)[pm] > near).sum()
        stat[i] = np.array([rm.sum(), missed, pm.sum(), false]) * mpps[t]
    fold, _ = read_folds(D / "zindi/folds_spatial.csv")
    layout = read_layout(D / "eda/layout.csv")
    at = {}
    for t, p in layout.items():
        at.setdefault(p, t)
    index = {t: i for i, t in enumerate(ids)}
    f = np.array([fold.get(t, -1) for t in ids])

    def neigh_mean(values, ring):
        out = np.zeros((len(ids), values.shape[1])); cnt = np.zeros(len(ids))
        for i, t in enumerate(ids):
            if t not in layout:
                continue
            c, x, y = layout[t]
            acc = []
            for dy in range(-ring, ring + 1):
                for dx in range(-ring, ring + 1):
                    o = at.get((c, x + dx, y + dy))
                    if (dx or dy) and o in index:
                        acc.append(values[index[o]])
            if acc:
                out[i] = np.mean(acc, 0); cnt[i] = len(acc)
        return out, cnt

    z8, n8 = neigh_mean(z, 1)
    z24, n24 = neigh_mean(z, 2)
    s8, _ = neigh_mean(stat, 1)
    s24, _ = neigh_mean(stat, 2)
    A = np.c_[stat[:, 2], (stat[:, 2] > 0)]
    sets = {"A  model's own output": A, "B  + own features": np.c_[A, z], "C  + 8 neighbours' features": np.c_[A, z, z8, n8],
            "D  + 24 neighbours' features": np.c_[A, z, z8, n8, z24, n24], "E  A + neighbours' labels (upper bound)": np.c_[A, s8, s24, n8, n24],
            "F  D + neighbours' labels": np.c_[A, z, z8, n8, z24, n24, s8, s24]}
    targets = {"missed >= 30 m": stat[:, 1] >= 30, "false >= 30 m": stat[:, 3] >= 30,
               "label has >= 150 m and the model drew < 25% of it": (stat[:, 0] >= 150) & (stat[:, 1] > 0.75 * stat[:, 0])}
    print(f"{len(ids)} out-of-fold tiles (r1 ConvNeXt-tiny 5-fold, post_ctx_v4)")
    for name, y in targets.items():
        print(f"\ntarget: {name}  (base rate {100 * y.mean():.1f}%)")
        for label, X in sets.items():
            p = np.zeros(len(ids))
            for k in sorted(set(f)):
                tr, te = f != k, f == k
                m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=1.0, random_state=0)
                m.fit(X[tr], y[tr])
                p[te] = m.predict_proba(X[te])[:, 1]
            order = np.argsort(-p)
            top = order[:max(1, int(0.05 * len(ids)))]
            print(f"  {label:42s} AUC {roc_auc_score(y, p):.3f}   precision in the top 5% {100 * y[top].mean():.0f}%")
    np.savez(D / "eda/metric/mappedness_feats.npz", ids=np.array(ids), stat=stat, z=z, fold=f)


if __name__ == "__main__":
    main()
