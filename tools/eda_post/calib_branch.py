"""(1) Is the model honest at low probabilities? Share of pixels inside the 2 m label band, by predicted probability.
(2) At label junctions the prediction runs straight past: how long is the side road that was not found?"""
import pickle, sys
from pathlib import Path
import numpy as np
from scipy import ndimage
ROOT = Path("/Users/hongtaeyang/Desktop/대회/HOTOSM")
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from exp_junction_nodes import HOLE_PX, MPP, graph_of, kind_of, node_degrees
from hotroad.infer import load_probs
from hotroad.scorer_raster import draw_mask, drop_small_fragments

D = Path.home() / "대회_data" / "HOTOSM"
data = pickle.loads(Path(sys.argv[1]).read_bytes())
pred, refs, w, mpps = data["pred"], data["refs"], data["w"], data["mpps"]
edges = np.array([0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9, 1.0001])
tot = np.zeros((2, len(edges) - 1)); pos = np.zeros((2, len(edges) - 1))
tot_far = np.zeros(len(edges) - 1); pos_far = np.zeros(len(edges) - 1)
branch = []       # (weight, length m of the unfound side road at a target junction)
for k in range(5):
    c = load_probs(D / "runs" / "oof_r1_ctxp" / f"f{k}.npz")
    M = int(c["margin"])
    for i, t in enumerate(c["ids"]):
        if t not in pred:
            continue
        pr = c["probs"][i][:, M:M + 256, M:M + 256].astype(np.float32) / 255.0
        ref_mask = draw_mask(refs[t], 256, 256)
        d_ref = ndimage.distance_transform_edt(~ref_mask) if ref_mask.any() else np.full((256, 256), 1e9)
        p_mask = draw_mask(pred[t], 256, 256)
        d_pred = ndimage.distance_transform_edt(~p_mask) if p_mask.any() else np.full((256, 256), 1e9)
        for ch, half in ((0, 3.0), (1, 1.0)):
            inside = d_ref * mpps[t] <= half
            idx = np.digitize(pr[ch].ravel(), edges) - 1
            tot[ch] += w[t] * np.bincount(idx, minlength=len(edges) - 1)[: len(edges) - 1]
            pos[ch] += w[t] * np.bincount(idx, weights=inside.ravel().astype(float), minlength=len(edges) - 1)[: len(edges) - 1]
        far = (d_pred * mpps[t] > 4.0).ravel()             # pixels more than 4 m from any predicted line
        inside = (d_ref * mpps[t] <= 1.0).ravel()
        idx = np.digitize(pr[1].ravel(), edges) - 1
        tot_far += w[t] * np.bincount(idx[far], minlength=len(edges) - 1)[: len(edges) - 1]
        pos_far += w[t] * np.bincount(idx[far], weights=inside[far].astype(float), minlength=len(edges) - 1)[: len(edges) - 1]
        # ---- targets and their unfound branch
        if not refs[t] or not pred[t]:
            continue
        _, g_ref = graph_of(refs[t]); _, g_pred = graph_of(pred[t])
        if not g_ref.n or not g_pred.n:
            continue
        kept = drop_small_fragments(p_mask, MPP, 5.0)
        d_road = ndimage.distance_transform_edt(~kept) if kept.any() else np.full((256, 256), 1e9)
        deg = node_degrees(g_ref)
        for n in range(g_ref.n):
            xy = g_ref.xy[n] / MPP
            dn = float(np.hypot(g_pred.xy[:, 0] - g_ref.xy[n, 0], g_pred.xy[:, 1] - g_ref.xy[n, 1]).min()) / MPP
            r, cc = int(np.clip(round(xy[1]), 0, 255)), int(np.clip(round(xy[0]), 0, 255))
            if not (dn > HOLE_PX and d_road[r, cc] <= 8.0 and kind_of(xy, deg[n]) == "junction"):
                continue
            unfound = []
            for (u, v, poly), length in zip(g_ref.edges, g_ref.lengths):
                if n not in (u, v):
                    continue
                pp = poly / MPP
                ij = np.clip(np.round(pp).astype(int), 0, 255)
                miss = d_road[ij[:, 1], ij[:, 0]] > 8.0
                seg = np.r_[0.0, np.hypot(*np.diff(pp, axis=0).T)]
                unfound.append((float((seg * miss).sum()) * mpps[t], float(seg.sum()) * mpps[t]))
            if unfound:
                worst = max(unfound)                       # the branch with the most unfound length
                branch.append((w[t], worst[0], worst[1], min(x[1] for x in unfound)))
print("narrow channel (2 m band): predicted probability -> share of those pixels that are inside the label band")
for a, b, n, p, nf, pf in zip(edges[:-1], edges[1:], tot[1], pos[1], tot_far, pos_far):
    print(f"  {a:4.2f}..{min(b, 1):4.2f}: {100 * n / tot[1].sum():6.2f}% of pixels, {100 * p / max(n, 1):5.1f}% are label   |  "
          f"farther than 4 m from any predicted line: {100 * pf / max(nf, 1):5.1f}% are label ({100 * nf / tot_far.sum():6.2f}% of those pixels)")
print("wide channel (6 m band):")
for a, b, n, p in zip(edges[:-1], edges[1:], tot[0], pos[0]):
    print(f"  {a:4.2f}..{min(b, 1):4.2f}: {100 * n / tot[0].sum():6.2f}% of pixels, {100 * p / max(n, 1):5.1f}% are label")
br = np.array(branch)
wt = br[:, 0]
def q(x, p):
    o = np.argsort(x); c = np.cumsum(wt[o]) / wt.sum(); return float(x[o][np.searchsorted(c, p)])
print(f"\n{wt.sum():.0f} target junctions. Unfound length of their least-found branch: median {q(br[:, 1], .5):.1f} m, "
      f"25% {q(br[:, 1], .25):.1f} m, 75% {q(br[:, 1], .75):.1f} m, 90% {q(br[:, 1], .9):.1f} m")
for lim in (1, 3, 5, 10, 20):
    print(f"  unfound branch shorter than {lim:2d} m: {100 * (wt * (br[:, 1] < lim)).sum() / wt.sum():5.1f}%")
print(f"shortest branch at the junction (whole length in the tile): median {q(br[:, 3], .5):.1f} m; shorter than 5 m: {100 * (wt * (br[:, 3] < 5)).sum() / wt.sum():.1f}%")
