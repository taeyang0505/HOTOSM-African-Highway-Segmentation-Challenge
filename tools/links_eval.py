"""End-to-end score of learned gap closing on out-of-fold caches: each fold's tiles use the model trained without it.

    python -I tools/links_eval.py --probs runs/oof_r1_ctx/f0.npz ... --post configs/post_ctx_v5_ens.yaml \
        --models eda/links/models --thr 0.4 0.5 0.6
Prints the rule baseline (the post config as is) and every threshold, test-like tiles, city-weighted, `lb` profile.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "eda_metric"))
from hotroad.metrics import ScoreCfg, aggregate, score_dataset  # noqa: E402
from hotroad.postprocess import PostCfg, probs_to_lines  # noqa: E402
from hotroad.testlike import read_folds  # noqa: E402
from tile_anatomy import DATA, load_all  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--models", required=True, help="folder with model_f{k}.joblib (or model_all.joblib with --all)")
    ap.add_argument("--all", action="store_true", help="use model_all.joblib for every tile (not out-of-fold)")
    ap.add_argument("--thr", nargs="+", type=float, default=[0.5])
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    labels, probs, mpps, presence, present, margin, keep, weights = load_all(args.probs, None, args.workers)
    fold, _ = read_folds(DATA / "zindi/folds_spatial.csv")
    base = PostCfg.from_dict(yaml.safe_load(Path(args.post).read_text()))
    cfg_s = ScoreCfg(profile="lb")
    refs = {t: labels[t] for t in keep}
    w = [weights[t] for t in keep]
    folds = sorted({fold[t] for t in keep}) if not args.all else [None]

    def run(make_cfg):
        lines = {}
        for k in folds:
            ids = [t for t in keep if k is None or fold[t] == k]
            lines.update(probs_to_lines({t: probs[t] for t in ids}, mpps, make_cfg(k), workers=args.workers,
                                        presence={t: presence[t] for t in ids}, margin=margin, present=present or None))
        _, tiles = score_dataset(lines, refs, mpps, cfg=cfg_s, workers=args.workers, return_tiles=True)
        return aggregate([tiles[t] for t in keep], cfg_s, w)

    def show(name, a):
        print(f"{name:28s} {a['score']:.4f}  F1 {a['f1']:.4f} ({a['precision']:.3f}/{a['recall']:.3f})  APLS {a['apls']:.4f}  "
              f"TOPO {a['topo']:.4f} ({a['topo_p']:.3f}/{a['topo_r']:.3f})", flush=True)

    show("rule bridges (as configured)", run(lambda k: base))
    show("no bridges", run(lambda k: replace(base, bridge_m=0.0)))
    mdir = Path(args.models)
    for thr in args.thr:
        show(f"learned links >= {thr}", run(lambda k: replace(base, link_model=str(mdir / ("model_all.joblib" if k is None else f"model_f{k}.joblib")),
                                                            link_thr=thr)))


if __name__ == "__main__":
    main()
