"""Train the link classifier (hotroad/links.py) leave-one-fold-out, and one model on all folds.

    python -I tools/links_train.py --data eda/links/r1_oof.npz --out-dir eda/links/models
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score


def make():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
                                          l2_regularization=1.0, random_state=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    d = np.load(args.data, allow_pickle=True)
    X, y, fold, names = d["X"], d["y"], d["fold"], list(d["features"])
    lab = y >= 0
    X, y, fold = X[lab], y[lab].astype(int), fold[lab]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(y)} labelled candidates, positive {y.mean():.3f}")
    # the straight-bridge rule of post_ctx_v5_ens as a reference classifier
    rule = (X[:, names.index("d_m")] <= 16.0) & (X[:, names.index("cos_head")] >= np.cos(np.deg2rad(25.7338))) \
        & (X[:, names.index("n_mean")] * 0.935 + X[:, names.index("w_mean")] * 0.065 >= 0.0787)
    rule_first = rule & (X[:, names.index("rank_in_leaf")] == 0)
    oof = np.zeros(len(y))
    for k in sorted(set(fold)):
        tr, te = fold != k, fold == k
        m = make().fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
        joblib.dump(m, out / f"model_f{k}.joblib")
        print(f"fold {k}: AUC {roc_auc_score(y[te], oof[te]):.3f}  n={te.sum()}  positive {y[te].mean():.3f}")
    print(f"all folds: AUC {roc_auc_score(y, oof):.3f}")
    for name, r in (("rule (any rank)", rule), ("rule (rank 0)", rule_first)):
        tp = (r & (y == 1)).sum()
        print(f"{name}: picks {r.sum()}, precision {tp / max(r.sum(), 1):.3f}, recall {tp / max(y.sum(), 1):.3f}")
    for thr in (0.3, 0.4, 0.5, 0.6, 0.7):
        r = oof >= thr
        tp = (r & (y == 1)).sum()
        print(f"model >= {thr}: picks {r.sum()}, precision {tp / max(r.sum(), 1):.3f}, recall {tp / max(y.sum(), 1):.3f}")
    joblib.dump(make().fit(X, y), out / "model_all.joblib")
    np.save(out / "oof_scores.npy", oof)
    print("saved", out)


if __name__ == "__main__":
    main()
