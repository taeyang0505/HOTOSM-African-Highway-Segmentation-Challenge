"""How good is the tile-level decision 'does the label have any road here'? Presence head vs simple map statistics."""
import pickle, sys
from pathlib import Path
import numpy as np
ROOT = Path("/Users/hongtaeyang/Desktop/대회/HOTOSM")
sys.path.insert(0, str(ROOT))
from hotroad.infer import load_probs
from sklearn.metrics import roc_auc_score, average_precision_score
D = Path.home() / "대회_data" / "HOTOSM"
data = pickle.loads(Path(sys.argv[1]).read_bytes())
pred, refs, w, mpps = data["pred"], data["refs"], data["w"], data["mpps"]
tiles = pickle.loads(Path(sys.argv[1]).with_name("tiles_r1_v4.pkl").read_bytes())
def length(lines, mpp):
    return float(sum(np.hypot(*np.diff(np.asarray(ln, float), axis=0).T).sum() for ln in lines)) * mpp
rows = []
for k in range(5):
    c = load_probs(D / "runs" / "oof_r1_ctxp" / f"f{k}.npz"); M = int(c["margin"])
    for i, t in enumerate(c["ids"]):
        if t not in pred: continue
        pr = c["probs"][i][:, M:M + 256, M:M + 256].astype(np.float32) / 255.0
        rows.append((t, k, w[t], length(refs[t], mpps[t]), length(pred[t], mpps[t]), float(c["presence"][i]),
                     float(pr[1].max()), float((pr[1] > 0.5).sum()) * mpps[t] ** 2, float(pr[0].max()), float((pr[0] > 0.5).sum()) * mpps[t] ** 2,
                     float(np.sort(pr[1].ravel())[-200:].mean()), float(pr[0].mean()), float(pr[1].mean())))
ids = [r[0] for r in rows]; A = np.array([r[1:] for r in rows], float)
fold, wt, ref_len, pred_len, pres = A[:, 0], A[:, 1], A[:, 2], A[:, 3], A[:, 4]
y = ref_len > 0
print(f"{len(rows)} tiles; label has a road on {100 * np.average(y, weights=wt):.1f}% (weighted)")
names = ["presence head", "narrow max", "narrow area>0.5 (m2)", "wide max", "wide area>0.5 (m2)", "narrow top-200 mean", "wide mean", "narrow mean"]
for j, n in enumerate(names):
    x = A[:, 4 + j]
    print(f"  {n:24s} AUC {roc_auc_score(y, x, sample_weight=wt):.4f}   AP(no-road) {average_precision_score(~y, -x, sample_weight=wt):.3f}")
# what the current pipeline decides
drew = pred_len > 0
for name, m in (("label road & drew", y & drew), ("label road & drew nothing", y & ~drew), ("label empty & drew", ~y & drew), ("label empty & drew nothing", ~y & ~drew)):
    print(f"  {name:28s} {100 * wt[m].sum() / wt.sum():5.1f}% of tiles   presence median {np.median(pres[m]):.3f} (10%..90% {np.percentile(pres[m], 10):.3f}..{np.percentile(pres[m], 90):.3f})"
          f"   label m median {np.median(ref_len[m]):.0f}")
# cross-validated combination
from sklearn.ensemble import HistGradientBoostingClassifier
X = A[:, 4:]
oof = np.zeros(len(y))
for k in range(5):
    tr, te = fold != k, fold == k
    m = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.06, max_iter=250, l2_regularization=1.0).fit(X[tr], y[tr], sample_weight=wt[tr])
    oof[te] = m.predict_proba(X[te])[:, 1]
print(f"  {'boosted trees on all 8':24s} AUC {roc_auc_score(y, oof, sample_weight=wt):.4f}   AP(no-road) {average_precision_score(~y, -oof, sample_weight=wt):.3f}")
# among the tiles the pipeline drew on: can anything tell the empty-label ones?
m = drew
print(f"among tiles we drew on ({m.sum()}): presence AUC {roc_auc_score(y[m], pres[m], sample_weight=wt[m]):.4f}, boosted {roc_auc_score(y[m], oof[m], sample_weight=wt[m]):.4f}")
m = ~drew
print(f"among tiles we left empty ({m.sum()}): presence AUC {roc_auc_score(y[m], pres[m], sample_weight=wt[m]):.4f}, boosted {roc_auc_score(y[m], oof[m], sample_weight=wt[m]):.4f}")
np.save(Path(sys.argv[1]).with_name("presence_rows.npy"), np.c_[A, oof])
