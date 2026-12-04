"""Tiles with few neighbours: is the context prediction (missing neighbours are black on the canvas) worse than predicting the tile alone?

    python -I tools/eda_metric/edge_tiles.py

r1 5-fold out-of-fold predictions, test-like tiles. For every bucket of "neighbours present" the leaderboard-style score of
  ctx   context inference (runs/oof_r1_ctxp, configs/post_ctx_v4.yaml)
  solo  the tile predicted on its own with 8-view TTA (runs/oof_r1, configs/post_v2.yaml)
  best  per bucket, whichever of the two is higher (what an "adaptive" rule by neighbour count could reach at most)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hotroad.infer import load_probs  # noqa: E402
from hotroad.metrics import ScoreCfg, aggregate, score_dataset  # noqa: E402
from hotroad.postprocess import PostCfg, probs_to_lines  # noqa: E402
from tile_anatomy import DATA, load_all  # noqa: E402

R = Path(__file__).resolve().parents[2]
W = 3


def main() -> None:
    ctx = sorted((DATA / "runs/oof_r1_ctxp").glob("f*.npz"))
    labels, probs, mpps, presence, present, margin, keep, weights = load_all([str(p) for p in ctx], None, W)
    post = PostCfg.from_dict(yaml.safe_load((R / "configs/post_ctx_v4.yaml").read_text()))
    lines = probs_to_lines({t: probs[t] for t in keep}, mpps, post, workers=W, presence={t: presence[t] for t in keep}, margin=margin, present=present or None)
    refs = {t: labels[t] for t in keep}
    cfg = ScoreCfg(profile="lb")
    _, t_ctx = score_dataset(lines, refs, mpps, cfg=cfg, workers=W, return_tiles=True)
    nb = {t: int(present[t].sum()) - 1 for t in keep}
    del probs, lines
    sp, sm, spres = {}, {}, {}
    for path in sorted((DATA / "runs/oof_r1").glob("f*.npz")):
        c = load_probs(str(path))
        for i, t in enumerate(c["ids"]):
            if t in nb:
                sp[t], sm[t], spres[t] = c["probs"][i], float(c["mpp"][i]), float(c["presence"][i])
    post2 = PostCfg.from_dict(yaml.safe_load((R / "configs/post_v2.yaml").read_text()))
    lines2 = probs_to_lines(sp, sm, post2, workers=W, presence=spres)
    _, t_solo = score_dataset(lines2, {t: refs[t] for t in sp}, sm, cfg=cfg, workers=W, return_tiles=True)
    both = [t for t in keep if t in t_solo]
    print(f"{len(both)} test-like tiles with both predictions")
    print("neighbours | tiles | share | ctx score (F1 / APLS / TOPO) | solo score (F1 / APLS / TOPO)")
    pick = {}
    for lo, hi in ((8, 8), (5, 7), (3, 4), (0, 2)):
        sel = [t for t in both if lo <= nb[t] <= hi]
        w = [weights[t] for t in sel]
        a = aggregate([t_ctx[t] for t in sel], cfg, w); b = aggregate([t_solo[t] for t in sel], cfg, w)
        print(f"{lo}-{hi}        | {len(sel):5d} | {100 * sum(w) / sum(weights[t] for t in both):4.1f}% | {a['score']:.4f} ({a['f1']:.3f} / {a['apls']:.3f} / {a['topo']:.3f}) | "
              f"{b['score']:.4f} ({b['f1']:.3f} / {b['apls']:.3f} / {b['topo']:.3f})")
        for t in sel:
            pick[t] = t_solo[t] if b["score"] > a["score"] else t_ctx[t]
    w = [weights[t] for t in both]
    a = aggregate([t_ctx[t] for t in both], cfg, w); b = aggregate([t_solo[t] for t in both], cfg, w); c = aggregate([pick[t] for t in both], cfg, w)
    print(f"all: ctx {a['score']:.4f}, solo {b['score']:.4f}, better of the two per bucket {c['score']:.4f} ({c['score'] - a['score']:+.4f})")


if __name__ == "__main__":
    main()
