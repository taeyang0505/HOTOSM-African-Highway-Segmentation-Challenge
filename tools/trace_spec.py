"""A specialist for the roads the pipeline leaves out: a small image CNN that judges faint branches one by one.

Candidates are those of tools/eda_metric/trace_verifier2.py: the same post-processing with hysteresis (weak pixels >= --low kept
when connected to strong ones) gives extra branches; stretches farther than --far px from the normal output, ends tied to the
nearest point of it. A candidate is real when at least half of it lies within 4 m of a label line (branch-level labels: the
per-way position noise of the labels does not enter, unlike pixel training).

    # 1. candidates + image crops (6 channels: RGB with context, candidate line, WIDE (6 m) probability, normal output)
    python -I tools/trace_spec.py dump --probs runs/oof_r1_ctx/f1.npz ... --post configs/post_ctx_v5_ens.yaml --low 0.02 --out eda/trace/r1_f1234.npz
    python -I tools/trace_spec.py dump --probs runs/ens_f0_BRHV_1121.npz --post configs/post_ctx_v5_ens.yaml --low 0.02 --out eda/trace/ens_f0.npz
    # 2. train on one dump (group cross-validation inside it, and a final model), score the other end to end
    python -I tools/trace_spec.py train --train eda/trace/r1_f1234.npz --eval eda/trace/ens_f0.npz --out eda/trace/spec_r1
    python -I tools/trace_spec.py score --dump eda/trace/ens_f0.npz --pred eda/trace/spec_r1/pred_eval.npy --probs runs/ens_f0_BRHV_1121.npz --post ...
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "eda_metric"))
from hotroad.dataset import Neighbourhood, load_rows  # noqa: E402
from hotroad.metrics import ScoreCfg, score_tile  # noqa: E402
from hotroad.par import worker_pool  # noqa: E402
from hotroad.postprocess import PostCfg, probs_to_lines  # noqa: E402
from hotroad.scorer_raster import draw_mask  # noqa: E402
from hotroad.testlike import read_layout  # noqa: E402
from tile_anatomy import DATA, load_all  # noqa: E402

CROP = 128
TAB = ("length_m", "straight", "w_mean", "w_min", "w_p25", "n_mean", "n_min", "n_max", "n_p25", "joined", "at_border",
       "drawn_m", "dist_mean_m", "dist_max_m", "mpp")
_HOOD = None


def dense(line, step=1.0):
    p = np.asarray(line, dtype=np.float64)
    seg = np.hypot(*np.diff(p, axis=0).T)
    t = np.r_[0.0, np.cumsum(seg)]
    if t[-1] <= 0:
        return p[:1]
    s = np.unique(np.r_[np.arange(0.0, t[-1], step), t[-1]])
    return np.stack([np.interp(s, t, p[:, 0]), np.interp(s, t, p[:, 1])], axis=1)


def along(img, pts):
    ij = np.clip(pts.astype(int), 0, img.shape[0] - 1)
    return img[ij[:, 1], ij[:, 0]]


KEYS = ("hit_p", "n_p", "hit_r", "n_r", "apls", "t_hit", "t_pred", "t_ref")


def _stats(lines, ref, mpp, scfg):
    t = score_tile(lines, ref, mpp, (256, 256), scfg)
    s = np.array([np.nan if t[k] is None else t[k] for k in KEYS], dtype=np.float64)
    return np.r_[s, float(not np.isnan(s[4]))]


def _value(delta, grad, w):
    """Linearised change of the pooled leaderboard-style score when one tile's statistics change by delta."""
    a = np.nan_to_num(delta)
    return float(w * (grad[:8] @ np.r_[a[:4], 0.0, a[5:8]] + grad[8] * a[4] + grad[9] * delta[8]))


def score_gradient():
    """Gradient of the pooled score at the r1 5-fold baseline (eda/metric/cand_r1x5.npz), as in tools/links_oracle.py."""
    d = np.load(DATA / "eda/metric/cand_r1x5.npz", allow_pickle=True)
    k0 = int(np.argmin(np.abs(d["values"][:, 0] - 0.3965) + np.abs(d["values"][:, 1] - 47.0628)))
    S, w = d["stats"][k0], d["w"]
    tot = np.array([(w * S[:, j]).sum() for j in (0, 1, 2, 3, 5, 6, 7)])
    ok = ~np.isnan(S[:, 4])
    asum, wsum = (w[ok] * S[ok, 4]).sum(), w[ok].sum()

    def sc(t, a, n):
        p, r = t[0] / t[1], t[2] / t[3]
        f1 = 2 * p * r / (p + r)
        tp, tr = t[4] / t[5], t[4] / t[6]
        return .5 * f1 + .3 * a / n + .2 * 2 * tp * tr / (tp + tr)
    s0, gt = sc(tot, asum, wsum), np.zeros(7)
    for j in range(7):
        e = np.zeros(7)
        e[j] = tot[j] * 1e-4
        gt[j] = (sc(tot + e, asum, wsum) - s0) / e[j]
    ga = (sc(tot, asum * (1 + 1e-4), wsum) - s0) / (asum * 1e-4)
    gn = (sc(tot, asum, wsum * (1 + 1e-4)) - s0) / (wsum * 1e-4)
    return np.r_[gt[:4], 0.0, gt[4:], ga, gn]


def tile_job(args):
    """Candidates of one tile: (tile, path, run, label, length, tab features, crop)."""
    global _HOOD
    t, prob, mpp, l0, l1, lab, margin, low_far, join, min_len, size, wt, grad = args
    if _HOOD is None:
        _HOOD = Neighbourhood(load_rows(DATA / "zindi", "Train.csv", labels=False), read_layout(DATA / "eda/layout.csv", "train"),
                              ring=1, size=256, cache=16)
    if not l1:
        return []
    m = margin
    pe = prob[:, m:m + 256, m:m + 256].astype(np.float32) / 255.0
    # channel 0 = the 6 m wide band. NOT the map the post-processing thresholds (post_ctx_v5_ens: 0.065 wide + 0.935 narrow);
    # the comments here called it "narrow" / "thresholded" until 2026-12-04 (external review). Results of 12-04 used this channel.
    pfull = prob[0].astype(np.float32) / 255.0
    near = 4.0 / mpp
    om = draw_mask(l0, 256, 256)
    d_out = ndimage.distance_transform_edt(~om) if om.any() else np.full((256, 256), 1e3)
    lm = draw_mask(lab, 256, 256)
    # only label pixels the normal output does NOT already cover (farther than the 4 px line-F1 tolerance): a candidate
    # running parallel to a road that is already drawn must not count as real
    lm_far = lm & (d_out > 12.0)                          # label roads with no output at all nearby (not merely offset)
    lm = lm & (d_out > 4.0)
    d_lab = ndimage.distance_transform_edt(~lm) if lm.any() else np.full((256, 256), 1e3)
    d_far = ndimage.distance_transform_edt(~lm_far) if lm_far.any() else np.full((256, 256), 1e3)
    scfg = ScoreCfg(profile="lb")
    s0 = _stats(l0, lab, mpp, scfg)
    base_pts = np.vstack([dense(ln, 0.5) for ln in l0]) if l0 else np.zeros((0, 2))
    tree = cKDTree(base_pts) if len(base_pts) else None
    drawn = float(om.sum()) * mpp
    img = _HOOD.build(t)[0] if _HOOD.has(t) else None
    out = []
    for ln in l1:
        pts = dense(ln, 1.0)
        if len(pts) < 3:
            continue
        far = along(d_out, pts) > low_far
        start = None
        for k, flag in enumerate(list(far) + [False]):
            if flag and start is None:
                start = k
            elif not flag and start is not None:
                run = pts[start:k]
                start = None
                length = float(np.hypot(*np.diff(run, axis=0).T).sum()) * mpp
                if length < min_len:
                    continue
                path, joined = run.copy(), 0
                if tree is not None:
                    for end in (0, -1):
                        d, j = tree.query(run[end])
                        if d <= join:
                            q = base_pts[j]
                            path = np.vstack([q, path]) if end == 0 else np.vstack([path, q])
                            joined += 1
                e_border = sum(float(min(e[0], e[1], 256 - e[0], 256 - e[1])) <= 3 for e in (run[0], run[-1]))
                w_, n_ = along(pe[0], run), along(pe[1], run)
                f = [length, float(np.hypot(*(run[-1] - run[0]))) * mpp / max(length, 1e-6), float(w_.mean()), float(w_.min()),
                     float(np.percentile(w_, 25)), float(n_.mean()), float(n_.min()), float(n_.max()), float(np.percentile(n_, 25)),
                     float(joined), float(e_border), drawn, float(along(d_out, run).mean()) * mpp, float(along(d_out, run).max()) * mpp, mpp]
                y = float((along(d_lab, run) <= near).mean() >= 0.5)
                y2 = float((along(d_far, run) <= near).mean() >= 0.5)
                v = _value(_stats(list(l0) + [path], lab, mpp, scfg) - s0, grad, wt)
                out.append((t, path.astype(np.float32), y, length, np.array(f, np.float32), crop(img, pfull, m, l0, path, size), y2, v))
    return out


def crop(img, pfull, margin, l0, path, CROP=CROP):
    """6 x CROP x CROP uint8 around the candidate: RGB (mosaic, context included), candidate line, wide (6 m) prob, normal output."""
    lo, hi = path.min(0), path.max(0)
    c = (lo + hi) / 2
    half = max(48.0, float((hi - lo).max()) / 2 + 16)
    # mosaic coordinates: tile origin at (256, 256); probability window origin at (256 - margin)
    x0, y0 = c[0] - half, c[1] - half
    scale = CROP / (2 * half)
    M = np.array([[scale, 0, -x0 * scale], [0, scale, -y0 * scale]], np.float32)

    def warp(a, off):                                    # a's pixel (0, 0) sits at tile coordinate (-off, -off)
        return cv2.warpAffine(a, _shift(M, off, scale), (CROP, CROP), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    out = np.zeros((6, CROP, CROP), np.uint8)
    if img is not None:
        rgb = warp(img, 256)
        out[:3] = rgb.transpose(2, 0, 1)
    cand = np.zeros((CROP, CROP), np.uint8)
    pc = ((path - [x0, y0]) * scale * 8).round().astype(np.int32)
    cv2.polylines(cand, [pc], False, 255, 2, cv2.LINE_AA, shift=3)
    out[3] = cand
    out[4] = warp((pfull * 255).astype(np.uint8), margin)
    base = np.zeros((CROP, CROP), np.uint8)
    for ln in l0:
        q = ((np.asarray(ln) - [x0, y0]) * scale * 8).round().astype(np.int32)
        if len(q) >= 2:
            cv2.polylines(base, [q], False, 255, 2, cv2.LINE_AA, shift=3)
    out[5] = base
    return out


def _shift(M, off, scale):
    """Affine for an array whose pixel (0, 0) is tile coordinate (-off, -off)."""
    Mo = M.copy()
    Mo[:, 2] = M[:, 2] - off * scale
    return Mo


def cmd_dump(args):
    labels, probs, mpps, presence, present, margin, keep, weights = load_all(args.probs, None, args.workers)
    post = PostCfg.from_dict(yaml.safe_load(Path(args.post).read_text()))
    sub, pres = {t: probs[t] for t in keep}, {t: presence[t] for t in keep}
    L0 = probs_to_lines(sub, mpps, post, workers=args.workers, presence=pres, margin=margin, present=present or None)
    L1 = probs_to_lines(sub, mpps, replace(post, thr_low=args.low), workers=args.workers, presence=pres, margin=margin, present=present or None)
    grad = score_gradient()
    jobs = [(t, probs[t], mpps[t], L0[t], L1[t], labels[t], margin, args.far, args.join, args.min_len, args.crop, weights[t], grad) for t in keep]
    rows = []
    with worker_pool(args.workers) as pool:
        for r in pool.imap_unordered(tile_job, jobs, chunksize=8):
            rows.extend(r)
    group = {r["ID"]: r["group"] for r in csv.DictReader(open(DATA / "zindi/folds_spatial.csv"))}
    fold = {r["ID"]: int(r["fold"]) for r in csv.DictReader(open(DATA / "zindi/folds_spatial.csv"))}
    tiles = np.array([r[0] for r in rows])
    y = np.array([r[2] for r in rows], np.float32)
    lens = np.array([r[3] for r in rows], np.float32)
    paths = np.empty(len(rows), object)
    paths[:] = [r[1] for r in rows]
    np.savez_compressed(args.out, tile=tiles, y=y, length=lens, tab=np.stack([r[4] for r in rows]), crops=np.stack([r[5] for r in rows]),
                        paths=paths, group=np.array([group.get(t, "x") for t in tiles]), fold=np.array([fold.get(t, -1) for t in tiles]),
                        tab_names=np.array(TAB), y2=np.array([r[6] for r in rows], np.float32), v=np.array([r[7] for r in rows]))
    v = np.array([r[7] for r in rows])
    y2 = np.array([r[6] for r in rows])
    print(f"score value: {100 * (v > 0).mean():.1f}% of candidates raise the score; sum of positive values {v[v > 0].sum():+.4f}, of all {v.sum():+.4f}; "
          f"strict label (no output within 12 px of the label road): real {100 * (lens * y2).sum() / lens.sum():.1f}% of the length, value of those {v[y2 > 0.5].sum():+.4f}")
    print(f"{len(rows)} candidates on {len(set(tiles))} tiles, {lens.sum() / 1000:.1f} km, real {100 * (lens * y).sum() / lens.sum():.1f}% of the length")


def cmd_train(args):
    import torch
    import timm
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tr = np.load(args.train, allow_pickle=True)
    ev = np.load(args.eval, allow_pickle=True) if args.eval else None
    keep = tr["fold"] != args.exclude_fold if args.exclude_fold is not None else np.ones(len(tr["y"]), bool)
    Xc, Xt, y, w, g = tr["crops"][keep], tr["tab"][keep], tr["y"][keep], tr["length"][keep], tr["group"][keep]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mean = np.array([0.485, 0.456, 0.406, 0.0, 0.0, 0.0], np.float32)[:, None, None] * 255
    std = np.array([0.229, 0.224, 0.225, 0.5, 0.5, 0.5], np.float32)[:, None, None] * 255

    def make():
        m = timm.create_model(args.arch, pretrained=True, num_classes=1, in_chans=6)
        return m.to(dev)

    def batches(X, idx, aug):
        for s in range(0, len(idx), args.bs):
            b = idx[s:s + args.bs]
            x = (X[b].astype(np.float32) - mean) / std
            if aug:
                k = np.random.randint(4)
                x = np.rot90(x, k, axes=(2, 3))
                if np.random.rand() < 0.5:
                    x = x[:, :, :, ::-1]
            yield b, torch.from_numpy(np.ascontiguousarray(x)).to(dev)

    def fit(idx):
        m = make()
        opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=0.05)
        steps = args.epochs * ((len(idx) + args.bs - 1) // args.bs)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
        sw = w / w.mean()
        for ep in range(args.epochs):
            m.train()
            perm = np.random.permutation(idx)
            for b, x in batches(Xc, perm, True):
                logit = m(x)[:, 0]
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    logit, torch.from_numpy(y[b]).to(dev), weight=torch.from_numpy(sw[b].astype(np.float32)).to(dev))
                opt.zero_grad()
                loss.backward()
                opt.step()
                sch.step()
        return m

    @torch.no_grad()
    def predict(m, X):
        m.eval()
        ps = []
        for k in range(4):                                   # rotation TTA
            p = np.zeros(len(X), np.float32)
            for b, x in batches(X, np.arange(len(X)), False):
                p[b] = torch.sigmoid(m(torch.rot90(x, k, (2, 3)))[:, 0]).float().cpu().numpy()
            ps.append(p)
        return np.mean(ps, 0)

    np.random.seed(0)
    torch.manual_seed(0)
    oof_cnn, oof_tab = np.zeros(len(y)), np.zeros(len(y))
    for k, (a, b) in enumerate(GroupKFold(args.cv).split(Xt, y, g)):
        m = fit(a)
        oof_cnn[b] = predict(m, Xc[b])
        oof_tab[b] = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                                    random_state=0).fit(Xt[a], y[a], sample_weight=w[a]).predict_proba(Xt[b])[:, 1]
        print(f"cv fold {k}: cnn AUC {roc_auc_score(y[b], oof_cnn[b]):.3f}  tab AUC {roc_auc_score(y[b], oof_tab[b]):.3f}", flush=True)
    for name, p in (("cnn", oof_cnn), ("tab", oof_tab), ("mean", (oof_cnn + oof_tab) / 2)):
        print(f"train-set CV {name}: AUC {roc_auc_score(y, p):.3f}  length-weighted {roc_auc_score(y, p, sample_weight=w):.3f}")
        for thr in (0.4, 0.5, 0.6, 0.7):
            s = p >= thr
            print(f"    >= {thr}: precision by length {100 * (w[s] * y[s]).sum() / max(w[s].sum(), 1e-9):5.1f}%  real kept {100 * (w[s] * y[s]).sum() / (w * y).sum():5.1f}%")
    np.save(out / "oof_cnn.npy", oof_cnn)
    if ev is not None:
        m = fit(np.arange(len(y)))
        torch.save(m.state_dict(), out / "cnn_all.pt")
        pe_cnn = predict(m, ev["crops"])
        pe_tab = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                                random_state=0).fit(Xt, y, sample_weight=w).predict_proba(ev["tab"])[:, 1]
        ye, we = ev["y"], ev["length"]
        for name, p in (("cnn", pe_cnn), ("tab", pe_tab), ("mean", (pe_cnn + pe_tab) / 2)):
            print(f"eval set {name}: AUC {roc_auc_score(ye, p):.3f}  length-weighted {roc_auc_score(ye, p, sample_weight=we):.3f}")
            for thr in (0.4, 0.5, 0.6, 0.7):
                s = p >= thr
                print(f"    >= {thr}: precision by length {100 * (we[s] * ye[s]).sum() / max(we[s].sum(), 1e-9):5.1f}%  real kept {100 * (we[s] * ye[s]).sum() / (we * ye).sum():5.1f}%")
        np.savez(out / "pred_eval.npz", cnn=pe_cnn, tab=pe_tab)


def cmd_probe(args):
    """Frozen pretrained features (global + pooled under the candidate line) -> logistic regression. Robust with few samples."""
    import torch
    import timm
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tr = np.load(args.train, allow_pickle=True)
    ev = np.load(args.eval, allow_pickle=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    @torch.no_grad()
    def embed(crops, arch):
        kw = {"img_size": crops.shape[-1]} if "vit" in arch else {}
        m = timm.create_model(arch, pretrained=True, num_classes=0, **kw).to(dev).eval()
        cfg = m.pretrained_cfg
        mean = torch.tensor(cfg["mean"], device=dev)[None, :, None, None]
        std = torch.tensor(cfg["std"], device=dev)[None, :, None, None]
        feats = []
        for s in range(0, len(crops), 32):
            c = torch.from_numpy(crops[s:s + 32]).to(dev).float()
            x = (c[:, :3] / 255.0 - mean) / std
            f = m.forward_features(x)
            if f.ndim == 3:                                  # ViT tokens: drop class/register tokens, to a grid
                n = f.shape[1] - m.num_prefix_tokens
                g = int(round(n ** 0.5))
                f = f[:, m.num_prefix_tokens:].transpose(1, 2).reshape(len(c), -1, g, g)
            line = torch.nn.functional.adaptive_avg_pool2d(c[:, 3:4] / 255.0, f.shape[-2:])
            near = torch.nn.functional.adaptive_max_pool2d(c[:, 3:4] / 255.0, f.shape[-2:])
            pool = lambda w: (f * w).sum((2, 3)) / w.sum((2, 3)).clamp_min(1e-6)
            feats.append(torch.cat([f.mean((2, 3)), pool(line), pool(near)], 1).float().cpu().numpy())
        return np.concatenate(feats)

    def chan_stats(d):                                       # probability / existing-output context of the candidate
        c = d["crops"]
        line = c[:, 3] > 100
        pr = c[:, 4].astype(np.float32) / 255
        return np.stack([np.array([pr[i][line[i]].mean() if line[i].any() else 0 for i in range(len(c))]), pr.mean((1, 2)),
                         (c[:, 5] > 100).mean((1, 2))], 1)

    gtr, wev = tr["group"], ev["length"]
    if args.target == "v":                                   # does adding the candidate raise the score? weight = how much
        ytr, yev = (tr["v"] > 0).astype(np.float32), (ev["v"] > 0).astype(np.float32)
        swt = np.abs(tr["v"]) / np.abs(tr["v"]).mean() + 0.1
    else:
        ytr, yev = tr[args.target], ev[args.target]
        swt = np.ones(len(ytr))
    vev = ev["v"] if "v" in ev.files else np.zeros(len(yev))
    Ftr, Fev = [], []
    for arch in args.arch:
        Ftr.append(embed(tr["crops"], arch))
        Fev.append(embed(ev["crops"], arch))
        print(arch, Ftr[-1].shape, flush=True)
    Ttr, Tev = np.c_[tr["tab"], chan_stats(tr)], np.c_[ev["tab"], chan_stats(ev)]
    sets = {a: (Ftr[i], Fev[i]) for i, a in enumerate(args.arch)}
    if len(args.arch) > 1:
        sets["all"] = (np.concatenate(Ftr, 1), np.concatenate(Fev, 1))
    preds = {}
    for name, (A, B) in sets.items():
        for use_tab in (False, True):
            Xa, Xb = (np.c_[A, Ttr], np.c_[B, Tev]) if use_tab else (A, B)
            for C in args.C:
                mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
                oof = np.zeros(len(ytr))
                for a, b in GroupKFold(5).split(Xa, ytr, gtr):
                    oof[b] = mk().fit(Xa[a], ytr[a], logisticregression__sample_weight=swt[a]).predict_proba(Xa[b])[:, 1]
                pe = mk().fit(Xa, ytr, logisticregression__sample_weight=swt).predict_proba(Xb)[:, 1]
                key = f"{name.split('.')[0]}{'+tab' if use_tab else ''}_C{C}"
                preds[key] = pe
                line = f"{key:44s} CV AUC {roc_auc_score(ytr, oof):.3f}  eval AUC {roc_auc_score(yev, pe):.3f} (length-weighted {roc_auc_score(yev, pe, sample_weight=wev):.3f})"
                for thr in (0.5, 0.6, 0.7):
                    s = pe >= thr
                    line += f" | >={thr}: prec {100 * (wev[s] * yev[s]).sum() / max(wev[s].sum(), 1e-9):4.1f}% value {vev[s].sum():+.4f}"
                print(line, flush=True)
    print(f"eval candidates: sum of positive values {vev[vev > 0].sum():+.4f}, of all {vev.sum():+.4f}")
    np.savez(out / "pred_probe.npz", **preds)


def cmd_score(args):
    from hotroad.metrics import ScoreCfg, aggregate, score_dataset
    d = np.load(args.dump, allow_pickle=True)
    pr = np.load(args.pred)
    labels, probs, mpps, presence, present, margin, keep, weights = load_all(args.probs, None, args.workers)
    post = PostCfg.from_dict(yaml.safe_load(Path(args.post).read_text()))
    L0 = probs_to_lines({t: probs[t] for t in keep}, mpps, post, workers=args.workers, presence={t: presence[t] for t in keep},
                        margin=margin, present=present or None)
    refs = {t: labels[t] for t in keep}
    cfg = ScoreCfg(profile="lb")

    def score(sel):
        new = {t: list(L0[t]) for t in keep}
        for t, path, ok in zip(d["tile"], d["paths"], sel):
            if ok and t in new:
                new[t].append(np.asarray(path, np.float64))
        _, tiles = score_dataset(new, refs, mpps, cfg=cfg, workers=args.workers, return_tiles=True)
        return aggregate([tiles[t] for t in keep], cfg, [weights[t] for t in keep])

    base = score(np.zeros(len(d["y"]), bool))
    show = lambda n, s: print(f"{n:34s} {s['score']:.4f}  F1 {s['f1']:.4f} ({s['precision']:.3f}/{s['recall']:.3f})  APLS {s['apls']:.4f}  "
                              f"TOPO {s['topo']:.4f}  ({s['score'] - base['score']:+.4f})", flush=True)
    show("normal output", base)
    show("+ real candidates (answer used)", score(d["y"] > 0.5))
    if "v" in d.files:
        show("+ strict-real candidates (answer)", score(d["y2"] > 0.5))
        show("+ candidates with value > 0 (answer)", score(d["v"] > 0))
    keys = args.keys or (["cnn", "tab", "mean"] if "cnn" in pr.files else pr.files)
    for key in keys:
        p = (pr["cnn"] + pr["tab"]) / 2 if key == "mean" else pr[key]
        for thr in args.thr:
            show(f"+ {key} >= {thr}", score(p >= thr))


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("dump")
    a.add_argument("--probs", nargs="+", required=True)
    a.add_argument("--post", required=True)
    a.add_argument("--low", type=float, default=0.02)
    a.add_argument("--far", type=float, default=5.0)
    a.add_argument("--join", type=float, default=10.0)
    a.add_argument("--min-len", type=float, default=4.0)
    a.add_argument("--out", required=True)
    a.add_argument("--crop", type=int, default=CROP, help="crop side in pixels")
    a.add_argument("--workers", type=int, default=12)
    b = sp.add_parser("train")
    b.add_argument("--train", required=True)
    b.add_argument("--eval")
    b.add_argument("--exclude-fold", type=int, default=None)
    b.add_argument("--out", required=True)
    b.add_argument("--arch", default="resnet18.a1_in1k")
    b.add_argument("--epochs", type=int, default=8)
    b.add_argument("--bs", type=int, default=64)
    b.add_argument("--lr", type=float, default=5e-4)
    b.add_argument("--cv", type=int, default=5)
    c = sp.add_parser("score")
    c.add_argument("--dump", required=True)
    c.add_argument("--pred", required=True)
    c.add_argument("--probs", nargs="+", required=True)
    c.add_argument("--post", required=True)
    c.add_argument("--thr", nargs="+", type=float, default=[0.5, 0.6, 0.7])
    c.add_argument("--keys", nargs="*", help="which prediction columns of --pred to score (default: all)")
    c.add_argument("--workers", type=int, default=12)
    e = sp.add_parser("probe")
    e.add_argument("--train", required=True)
    e.add_argument("--eval", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--arch", nargs="+", default=["vit_small_patch14_dinov2.lvd142m", "convnext_tiny.fb_in22k_ft_in1k"])
    e.add_argument("--C", nargs="+", type=float, default=[0.001, 0.01])
    e.add_argument("--target", default="y", choices=["y", "y2", "v"], help="y: covers a label road the output misses; y2: strict; v: raises the score")
    args = ap.parse_args()
    {"dump": cmd_dump, "train": cmd_train, "score": cmd_score, "probe": cmd_probe}[args.cmd](args)


if __name__ == "__main__":
    main()
