"""Is there any signal for a side road at the label junctions the prediction runs straight past?

Points every 4 px along the predicted lines. For each: the strongest mean probability along a 4..14 px ray leaving the
line sideways (both sides, directions within 50 degrees of the normal), in the wide and the narrow channel.
Positive = within 10 px of a target (label junction on a predicted road with no predicted node within 16 px)."""
import pickle, sys
from pathlib import Path
import numpy as np
from scipy import ndimage
ROOT = Path("/Users/hongtaeyang/Desktop/대회/HOTOSM")
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from exp_junction_nodes import HOLE_PX, MPP, graph_of, kind_of, node_degrees
from hotroad.infer import load_probs
from hotroad.scorer_raster import drop_small_fragments

D = Path.home() / "대회_data" / "HOTOSM"
data = pickle.loads(Path(sys.argv[1]).read_bytes())
pred, refs, w = data["pred"], data["refs"], data["w"]
probs = {}
for k in range(5):
    c = load_probs(D / "runs" / "oof_r1_ctxp" / f"f{k}.npz")
    M = int(c["margin"])
    for i, t in enumerate(c["ids"]):
        if t in pred:
            probs[t] = c["probs"][i]
ANG = np.deg2rad(np.arange(-50, 51, 10))
import os
R0, R1 = float(os.environ.get("R0", 4)), float(os.environ.get("R1", 14))
R = np.arange(R0, R1 + 0.5, 1.0)

def sample(img, pts):
    return ndimage.map_coordinates(img, [pts[..., 1], pts[..., 0]], order=1, mode="nearest")

rows = []   # (weight, positive, wide, narrow, wide_on, narrow_on)
tgt_total = tgt_cov = 0.0
for t in pred:
    if not pred[t]:
        continue
    targets = []
    p_mask, g_pred = graph_of(pred[t])
    nodes_p = g_pred.xy / MPP if g_pred.n else np.zeros((0, 2))
    if refs[t]:
        _, g_ref = graph_of(refs[t])
        if g_ref.n:
            kept = drop_small_fragments(p_mask, MPP, 5.0)
            d_road = ndimage.distance_transform_edt(~kept) if kept.any() else np.full((256, 256), 1e9)
            deg = node_degrees(g_ref)
            for k in range(g_ref.n):
                xy = g_ref.xy[k] / MPP
                dn = float(np.hypot(nodes_p[:, 0] - xy[0], nodes_p[:, 1] - xy[1]).min()) if len(nodes_p) else 1e9
                r, c = int(np.clip(round(xy[1]), 0, 255)), int(np.clip(round(xy[0]), 0, 255))
                if dn > HOLE_PX and d_road[r, c] <= 8.0 and kind_of(xy, deg[k]) == "junction":
                    targets.append(xy)
    targets = np.array(targets).reshape(-1, 2)
    pr = probs[t].astype(np.float32) / 255.0
    covered = np.zeros(len(targets), bool)
    for ln in pred[t]:
        ln = np.asarray(ln, float)
        seg = np.hypot(*np.diff(ln, axis=0).T)
        cum = np.r_[0.0, np.cumsum(seg)]
        if cum[-1] < 8:
            continue
        s = np.arange(4.0, cum[-1] - 3.9, 4.0)
        pts = np.stack([np.interp(s, cum, ln[:, 0]), np.interp(s, cum, ln[:, 1])], 1)
        a = np.stack([np.interp(s - 3, cum, ln[:, 0]), np.interp(s - 3, cum, ln[:, 1])], 1)
        b = np.stack([np.interp(s + 3, cum, ln[:, 0]), np.interp(s + 3, cum, ln[:, 1])], 1)
        tv = b - a
        tv /= np.maximum(np.hypot(tv[:, 0], tv[:, 1]), 1e-9)[:, None]
        base = np.arctan2(tv[:, 1], tv[:, 0])
        best = np.zeros((2, len(s)))
        for side in (np.pi / 2, -np.pi / 2):
            for da in ANG:
                ang = base + side + da
                d = np.stack([np.cos(ang), np.sin(ang)], 1)
                ray = pts[:, None, :] + R[None, :, None] * d[:, None, :] + M          # window coordinates
                for ch in (0, 1):
                    best[ch] = np.maximum(best[ch], sample(pr[ch], ray).mean(1))
        on = [sample(pr[ch], pts + M) for ch in (0, 1)]
        far = np.array([float(np.hypot(nodes_p[:, 0] - p[0], nodes_p[:, 1] - p[1]).min()) if len(nodes_p) else 1e9 for p in pts])
        dt = np.array([float(np.hypot(targets[:, 0] - p[0], targets[:, 1] - p[1]).min()) if len(targets) else 1e9 for p in pts])
        for j in range(len(s)):
            if far[j] <= 12:
                continue
            rows.append((w[t], dt[j] <= 10.0, best[0, j], best[1, j], on[0][j], on[1][j]))
        if len(targets):
            dd = np.hypot(targets[:, None, 0] - pts[None, :, 0], targets[:, None, 1] - pts[None, :, 1])
            covered |= (dd.min(1) <= 10.0)
    tgt_total += w[t] * len(targets); tgt_cov += w[t] * covered.sum()
rows = np.array(rows, float)
wt, y = rows[:, 0], rows[:, 1] > 0
print(f"{len(rows)} points on predicted lines (>12 px from a predicted node); positives {100 * (wt * y).sum() / wt.sum():.2f}%; "
      f"targets with a sample point within 10 px: {100 * tgt_cov / max(tgt_total, 1e-9):.1f}% of {tgt_total:.0f}")
def auc(x):
    order = np.argsort(x); xs, ys, ws = x[order], y[order], wt[order]
    neg_below = np.cumsum(ws * ~ys)
    return float((ws * ys * neg_below).sum() / ((ws * ys).sum() * (ws * ~ys).sum()))
for name, col in (("side ray, wide channel", 2), ("side ray, narrow channel", 3), ("on-line wide", 4), ("on-line narrow", 5)):
    x = rows[:, col]
    print(f"{name:26s} AUC {auc(x):.3f}   positives: median {np.median(x[y]):.3f} (25%..75% {np.percentile(x[y], 25):.3f}..{np.percentile(x[y], 75):.3f})"
          f"   others: median {np.median(x[~y]):.3f} (75% {np.percentile(x[~y], 75):.3f}, 95% {np.percentile(x[~y], 95):.3f}, 99% {np.percentile(x[~y], 99):.3f})")
for col, name in ((2, "wide"), (3, "narrow")):
    x = rows[:, col]
    for thr in (0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5):
        sel = x >= thr
        print(f"  {name} side ray >= {thr:.2f}: {100 * (wt * sel).sum() / wt.sum():5.2f}% of points, precision {100 * (wt * sel * y).sum() / max((wt * sel).sum(), 1e-9):5.1f}%, "
              f"recall {100 * (wt * sel * y).sum() / (wt * y).sum():5.1f}%")
np.save(Path(sys.argv[1]).with_name(f"side_rows_{int(R0)}_{int(R1)}.npy"), rows)
