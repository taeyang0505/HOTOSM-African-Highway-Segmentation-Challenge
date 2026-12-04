"""Per-tile score statistics of several post-processing settings ("candidates") for the same probability maps.

    python -I tools/eda_metric/candidates.py --probs CACHE.npz [...] --post configs/post_ctx_v4.yaml --out DATA/eda/metric/cand_NAME.npz \
        [--thr 0.2 0.25 ...] [--min-len 47.06 15] [--set key=value ...]

Line F1 and TOPO are sums over tiles and APLS is a mean, so once every tile's counts are known for every candidate,
any rule that picks a candidate per tile can be scored by adding up - no post-processing or scoring has to be repeated.
tools/eda_metric/policy.py searches such rules. Saved: stats[K, T, 8] = hit_p, n_p, hit_r, n_r, apls (nan = not scored),
t_hit, t_pred, t_ref; label-free features per tile (predicted length at every candidate, presence, probability mass).
"""
from __future__ import annotations

import argparse
import itertools
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))          # python -I drops the script's folder
from hotroad.metrics import ScoreCfg, aggregate, score_dataset  # noqa: E402
from hotroad.postprocess import PostCfg, probs_to_lines  # noqa: E402
from hotroad.testlike import read_folds  # noqa: E402
from tile_anatomy import DATA, load_all  # noqa: E402

KEYS = ("hit_p", "n_p", "hit_r", "n_r", "apls", "t_hit", "t_pred", "t_ref")


def length_m(lines, mpp):
    return float(sum(np.hypot(*np.diff(np.asarray(ln, dtype=float), axis=0).T).sum() for ln in lines)) * mpp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", nargs="*", type=float, default=[0.2, 0.25, 0.3, 0.35, 0.3965, 0.45, 0.5, 0.6])
    ap.add_argument("--min-len", nargs="*", type=float, default=[47.0628, 15.0])
    ap.add_argument("--set", nargs="*", default=[], help="extra candidate axes, e.g. spur_m=6.89,0 bridge_m=9.8,20")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    labels, probs, mpps, presence, present, margin, keep, weights = load_all(args.probs, args.post, args.workers)
    base = PostCfg.from_dict(yaml.safe_load(Path(args.post).read_text()))
    axes = {"thr": args.thr, "min_len_m": args.min_len}
    for item in args.set:
        k, v = item.split("=")
        axes[k] = [float(x) for x in v.split(",")]
    names = list(axes)
    cands = [dict(zip(names, combo)) for combo in itertools.product(*[axes[n] for n in names])]
    refs = {t: labels[t] for t in keep}
    cfg = ScoreCfg(profile="lb")
    sub = {t: probs[t] for t in keep}
    pres = {t: presence[t] for t in keep}
    stats = np.zeros((len(cands), len(keep), len(KEYS)))
    plen = np.zeros((len(cands), len(keep)))
    for k, cand in enumerate(cands):
        lines = probs_to_lines(sub, mpps, replace(base, **cand), workers=args.workers, presence=pres, margin=margin, present=present or None)
        _, tiles = score_dataset(lines, refs, mpps, cfg=cfg, workers=args.workers, return_tiles=True)
        for i, t in enumerate(keep):
            stats[k, i] = [np.nan if tiles[t][key] is None else tiles[t][key] for key in KEYS]
            plen[k, i] = length_m(lines[t], mpps[t])
        a = aggregate([tiles[t] for t in keep], cfg, [weights[t] for t in keep])
        print(f"{k:3d} {cand} -> {a['score']:.4f} F1 {a['f1']:.4f} ({a['precision']:.3f}/{a['recall']:.3f}) APLS {a['apls']:.4f} "
              f"TOPO {a['topo']:.4f} ({a['topo_p']:.3f}/{a['topo_r']:.3f})", flush=True)
    m = margin
    mass = np.array([[float(probs[t][c][m:m + 256, m:m + 256].astype(np.float32).sum()) / 255.0 for c in range(probs[t].shape[0])] for t in keep])
    peak = np.array([[float(probs[t][c][m:m + 256, m:m + 256].max()) / 255.0 for c in range(probs[t].shape[0])] for t in keep])
    fold, _ = read_folds(DATA / "zindi/folds_spatial.csv")
    np.savez_compressed(args.out, stats=stats, plen=plen, ids=np.array(keep), w=np.array([weights[t] for t in keep]),
                        presence=np.array([presence[t] for t in keep]), mass=mass, peak=peak, mpp=np.array([mpps[t] for t in keep]),
                        fold=np.array([fold.get(t, -1) for t in keep]), cands=np.array([str(c) for c in cands]), names=np.array(names),
                        values=np.array([[c[n] for n in names] for c in cands]))
    print("saved", args.out)


if __name__ == "__main__":
    main()
