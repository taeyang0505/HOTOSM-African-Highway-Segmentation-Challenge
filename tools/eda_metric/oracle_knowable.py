"""Upper bound when only the errors that leave a trace in the model's output are fixed.

    python -I tools/eda_metric/oracle_knowable.py --probs CACHE.npz --post configs/post_ctx_v4.yaml

tools/oracle_budget.py fixes every missed / false road with the answer in hand. Here, with the answer in hand:
  missed label roads are added only where the model shows some trace (max probability within 5 px >= --trace), and they
      are drawn where a model would draw them: moved sideways by a random offset with the measured label scatter (--sigma m);
  false roads are removed only when the model was not sure of them (mean wide-band probability < --sure).
Roads without any trace (mapped paths the image does not show) and confident roads without a label (visible, unmapped)
stay wrong, and nothing is moved onto the label's position.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hotroad.metrics import ScoreCfg, aggregate, score_dataset  # noqa: E402
from hotroad.postprocess import PostCfg, probs_to_lines  # noqa: E402
from hotroad.scorer_raster import draw_mask  # noqa: E402
from oracle_budget import runs  # noqa: E402
from tile_anatomy import load_all  # noqa: E402


def sample(img, pts):
    ij = np.clip(np.asarray(pts).astype(int), 0, 255)
    return img[ij[:, 1], ij[:, 0]]


def shifted(pts, rng, sigma_px):
    p = np.asarray(pts, dtype=np.float64)
    d = p[-1] - p[0]
    n = np.array([-d[1], d[0]]) / max(float(np.hypot(*d)), 1e-9)
    return np.clip(p + n * rng.normal(0.0, sigma_px), 0.0, 256.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--trace", nargs="*", type=float, default=[0.02, 0.10, 0.30])
    ap.add_argument("--sure", type=float, default=0.9)
    ap.add_argument("--sigma", type=float, default=1.1, help="sideways scatter of the label around the model's line, metres")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    labels, probs, mpps, presence, present, margin, keep, weights = load_all(args.probs, args.post, args.workers)
    post = PostCfg.from_dict(yaml.safe_load(Path(args.post).read_text()))
    pred = probs_to_lines({t: probs[t] for t in keep}, mpps, post, workers=args.workers, presence={t: presence[t] for t in keep},
                          margin=margin, present=present or None)
    refs = {t: labels[t] for t in keep}
    cfg = ScoreCfg(profile="lb")

    def score(lines):
        _, tiles = score_dataset(lines, refs, mpps, cfg=cfg, workers=args.workers, return_tiles=True)
        return aggregate([tiles[t] for t in keep], cfg, [weights[t] for t in keep])

    rng = np.random.default_rng(0)
    names = ["all errors fixed, label positions kept as drawn by a model"] + [f"only errors with a trace >= {t:g}" for t in args.trace]
    var = {n: {} for n in names}
    tot = {"missed": 0.0, "false": 0.0, **{f"m{t:g}": 0.0 for t in args.trace}, "f_unsure": 0.0}
    for t in keep:
        m = margin
        p = probs[t][:, m:m + 256, m:m + 256].astype(np.float32) / 255.0
        near = 4.0 / mpps[t]
        sig = args.sigma / mpps[t]
        trace_map = ndimage.maximum_filter(p.max(0), size=11)
        lm, pm = draw_mask(refs[t], 256, 256), draw_mask(pred[t], 256, 256)
        p_true, p_false = runs(pred[t], lm, near, True), runs(pred[t], lm, near, False)
        l_missed = runs(refs[t], pm, near, False)
        unsure = [s for s in p_false if float(sample(p[0], s).mean()) < args.sure]
        sure = [s for s in p_false if float(sample(p[0], s).mean()) >= args.sure]
        moved = [shifted(s, rng, sig) for s in l_missed]
        strength = [float(np.median(sample(trace_map, s))) for s in l_missed]
        ln = lambda ss: sum(len(s) for s in ss) * mpps[t] * weights[t]      # noqa: E731
        tot["missed"] += ln(l_missed); tot["false"] += ln(p_false); tot["f_unsure"] += ln(unsure)
        var[names[0]][t] = p_true + moved
        for k, thr in enumerate(args.trace):
            sel = [mv for mv, st in zip(moved, strength) if st >= thr]
            tot[f"m{thr:g}"] += ln([s for s, st in zip(l_missed, strength) if st >= thr])
            var[names[k + 1]][t] = p_true + sure + sel
    base = score(pred)
    print(f"{len(keep)} tiles. missed label road with a trace: " + ", ".join(f">= {t:g}: {100 * tot[f'm{t:g}'] / tot['missed']:.0f}%" for t in args.trace)
          + f"; false road the model was not sure of (< {args.sure}): {100 * tot['f_unsure'] / tot['false']:.0f}%")
    print(f"{'current':62s} {base['score']:.4f}  F1 {base['f1']:.4f}  APLS {base['apls']:.4f}  TOPO {base['topo']:.4f}", flush=True)
    for n in names:
        s = score(var[n])
        print(f"{n:62s} {s['score']:.4f}  F1 {s['f1']:.4f}  APLS {s['apls']:.4f}  TOPO {s['topo']:.4f}   ({s['score'] - base['score']:+.4f})", flush=True)


if __name__ == "__main__":
    main()
