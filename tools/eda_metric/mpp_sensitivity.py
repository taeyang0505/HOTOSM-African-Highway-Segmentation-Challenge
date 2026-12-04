"""How much would the leaderboard metrics move if line F1 and TOPO were computed with another pixel size?

    python -I tools/eda_metric/mpp_sensitivity.py --probs CACHE.npz --post configs/post_ctx_v4.yaml

The live scorer behaves as if every tile were 0.25 m per pixel for line F1 and TOPO (APLS: true size), with the submission's
metres_per_pixel column left blank as in the sample file. This prints the same predictions scored with other values - only to
judge how much of the spread at the top of the leaderboard such a difference could explain. The submission file is not changed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hotroad.metrics import ScoreCfg, aggregate, score_dataset  # noqa: E402
from hotroad.postprocess import PostCfg, probs_to_lines  # noqa: E402
from tile_anatomy import load_all  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--mpp", nargs="*", type=float, default=[0.2953, 0.26, 0.25, 0.24, 0.23, 0.22, 0.20])
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    labels, probs, mpps, presence, present, margin, keep, weights = load_all(args.probs, args.post, args.workers)
    post = PostCfg.from_dict(yaml.safe_load(Path(args.post).read_text()))
    lines = probs_to_lines({t: probs[t] for t in keep}, mpps, post, workers=args.workers, presence={t: presence[t] for t in keep},
                           margin=margin, present=present or None)
    refs = {t: labels[t] for t in keep}
    print("pixel size assumed for line F1 and TOPO | score | line F1 (P/R) | APLS | TOPO (P/R)")
    for m in args.mpp:
        cfg = ScoreCfg(profile="lb", r_fixed_mpp=m)
        _, tiles = score_dataset(lines, refs, mpps, cfg=cfg, workers=args.workers, return_tiles=True)
        a = aggregate([tiles[t] for t in keep], cfg, [weights[t] for t in keep])
        print(f"{m:.4f} (1 m = {1 / m:.2f} px) | {a['score']:.4f} | {a['f1']:.4f} ({a['precision']:.3f}/{a['recall']:.3f}) | {a['apls']:.4f} | "
              f"{a['topo']:.4f} ({a['topo_p']:.3f}/{a['topo_r']:.3f})", flush=True)


if __name__ == "__main__":
    main()
