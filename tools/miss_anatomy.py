"""Why are reference roads missed? Splits every reference point (1 px steps, inside the tile) by what the pipeline did.

  hit         prediction within 4 px (the `lb` line-F1 tolerance: 1 m at 0.25 m/px)
  offset      prediction 4-12 px away (drawn, but beyond the tolerance)
  post-drop   no prediction within 12 px, yet the model's probability within 6 px reaches the threshold
  weak        model probability within 6 px between 0.1 and the threshold
  unseen      model probability within 6 px below 0.1
and the same for predicted points (precision side): hit / offset / extra. City-weighted, test-like interior tiles.
Also image statistics at the points (corridor contrast, greenness, brightness) per class.

    python -I tools/miss_anatomy.py --probs runs/ens_f0_BRHV_1121.npz --post configs/post_ctx_v5_ens.yaml --out eda/miss/f0.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "eda_metric"))
from hotroad.dataset import Neighbourhood, load_rows  # noqa: E402
from hotroad.par import worker_pool  # noqa: E402
from hotroad.postprocess import PostCfg, blend_channels, probs_to_lines  # noqa: E402
from hotroad.testlike import read_layout  # noqa: E402
from tile_anatomy import DATA, load_all  # noqa: E402

_HOOD = None
REF_CLS = ("hit", "offset", "post-drop", "weak", "unseen")
PRED_CLS = ("hit", "offset", "extra")


def dense(lines, step=1.0):
    pts = []
    for ln in lines:
        ln = np.asarray(ln, dtype=np.float64)
        for a, b in zip(ln[:-1], ln[1:]):
            n = max(1, int(np.ceil(np.hypot(*(b - a)) / step)))
            t = np.arange(n)[:, None] / n
            pts.append(a[None] * (1 - t) + b[None] * t)
        if len(ln):
            pts.append(ln[-1:])
    if not pts:
        return np.zeros((0, 2))
    p = np.concatenate(pts)
    return p[(p[:, 0] >= 0) & (p[:, 0] < 256) & (p[:, 1] >= 0) & (p[:, 1] < 256)]


def dist_map(lines):
    m = np.ones((256, 256), np.uint8)
    for ln in lines:
        ln = np.asarray(ln)
        if len(ln) >= 2:
            cv2.polylines(m, [np.round(ln * 8).astype(np.int32)], False, 0, 1, cv2.LINE_8, shift=3)
    return ndimage.distance_transform_edt(m)


def job(args):
    global _HOOD
    tid, prob, margin, ref, pred, thr, cw = args
    if _HOOD is None:
        rows = load_rows(DATA / "zindi", "Train.csv", labels=False)
        _HOOD = Neighbourhood(rows, read_layout(DATA / "eda/layout.csv", "train"), ring=0, size=256, cache=4)
    # the map the post-processing thresholds (channel blend of the post cfg). Until 2026-12-04 this read channel 0,
    # the 6 m wide band, which post_ctx_v5_ens weights only 0.065 (bug found by an external review)
    narrow = blend_channels(prob[:, margin:margin + 256, margin:margin + 256].astype(np.float32) / 255.0, cw)
    pmax = ndimage.maximum_filter(narrow, size=13)
    img = _HOOD.build(tid)[0].astype(np.float32) if _HOOD.has(tid) else None
    rp, pp = dense(ref), dense(pred)
    dpred, dref = dist_map(pred), dist_map(ref)
    out = {}
    if len(rp):
        ix = np.clip(np.round(rp).astype(int), 0, 255)
        d = dpred[ix[:, 1], ix[:, 0]] if pred else np.full(len(rp), 1e9)
        pm = pmax[ix[:, 1], ix[:, 0]]
        cls = np.where(d <= 4, 0, np.where(d <= 12, 1, np.where(pm >= thr, 2, np.where(pm >= 0.1, 3, 4))))
        out["ref"] = (cls, ix)
    if len(pp):
        ix = np.clip(np.round(pp).astype(int), 0, 255)
        d = dref[ix[:, 1], ix[:, 0]] if ref else np.full(len(pp), 1e9)
        out["pred"] = (np.where(d <= 4, 0, np.where(d <= 12, 1, 2)), ix)
    feats = {}
    if img is not None:
        sm = ndimage.gaussian_filter(img, sigma=(1, 1, 0))
        exg = 2 * sm[..., 1] - sm[..., 0] - sm[..., 2]
        bright = sm.mean(2)
        # corridor contrast: centre vs 8 px either side, along x and y, take the larger (direction-free approximation)
        sh = lambda a, dy, dx: np.roll(np.roll(a, dy, 0), dx, 1)
        cx = np.minimum(np.linalg.norm(sm - sh(sm, 0, 8), axis=2), np.linalg.norm(sm - sh(sm, 0, -8), axis=2))
        cy = np.minimum(np.linalg.norm(sm - sh(sm, 8, 0), axis=2), np.linalg.norm(sm - sh(sm, -8, 0), axis=2))
        contrast = np.maximum(cx, cy)
        for k, (cls, ix) in out.items():
            feats[k] = np.stack([exg[ix[:, 1], ix[:, 0]], bright[ix[:, 1], ix[:, 0]], contrast[ix[:, 1], ix[:, 0]]], 1)
    return tid, {k: (v[0], feats.get(k)) for k, v in out.items()}, narrow.mean()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--thr", type=float, default=None, help="probability threshold for 'post-drop' (default: post cfg)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    cfg = PostCfg.from_dict(yaml.safe_load(Path(args.post).read_text()))
    thr = args.thr if args.thr is not None else float(cfg.thr)
    labels, probs, mpps, presence, present, margin, keep, weights = load_all(args.probs, None, args.workers)
    lines = probs_to_lines({t: probs[t] for t in keep}, mpps, cfg, workers=args.workers,
                           presence={t: presence[t] for t in keep}, margin=margin, present=present or None)
    jobs = [(t, probs[t], margin, labels[t], lines.get(t) or [], thr, cfg.channel_weights) for t in keep]
    res = {}
    with worker_pool(args.workers) as pool:
        for tid, r, _ in pool.imap_unordered(job, jobs, chunksize=8):
            res[tid] = r
    for side, names in (("ref", REF_CLS), ("pred", PRED_CLS)):
        tot = np.zeros(len(names)); fsum = np.zeros((len(names), 3)); fn = np.zeros(len(names))
        tile_empty_pred = 0.0
        for t in keep:
            if side not in res[t]:
                continue
            cls, f = res[t][side]
            w = weights[t]
            tot += w * np.bincount(cls, minlength=len(names))
            if side == "ref" and not lines.get(t):
                tile_empty_pred += w * len(cls)
            if f is not None:
                for c in range(len(names)):
                    s = cls == c
                    fsum[c] += w * f[s].sum(0); fn[c] += w * s.sum()
        share = tot / tot.sum()
        print(f"\n{side} points (city-weighted share):")
        for c, nm in enumerate(names):
            m = fsum[c] / max(fn[c], 1e-9)
            print(f"  {nm:10s} {share[c]:.3f}   greenness {m[0]:6.1f}  brightness {m[1]:6.1f}  corridor contrast {m[2]:6.1f}")
        if side == "ref":
            print(f"  (share of reference points in tiles where nothing was predicted: {tile_empty_pred / tot.sum():.3f})")
    np.savez_compressed(args.out, **{f"{t}|{k}": v[0] for t, r in res.items() for k, v in r.items()})


if __name__ == "__main__":
    main()
