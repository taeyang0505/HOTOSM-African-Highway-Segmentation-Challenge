"""Second-chance output for tiles that come out empty: what is it worth under each scorer?

    python -I tools/rescue_study.py --probs oof/f*.npz --post POST.yaml --data-dir DATA/zindi \
        --layout DATA/eda/layout.csv --folds DATA/zindi/folds_spatial.csv

Only tiles that the configured post-processing leaves empty are recomputed and rescored.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.infer import load_probs  # noqa: E402
from hotroad.io import parse_lines, read_rows, to_float  # noqa: E402
from hotroad.metrics import ScoreCfg, aggregate, score_dataset  # noqa: E402
from hotroad.postprocess import PostCfg, probs_to_lines  # noqa: E402
from hotroad.testlike import city_weights, interior_tiles, read_folds, read_layout  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--profile", nargs="+", default=["vector", "raster"])
    ap.add_argument("--thr", nargs="+", type=float, default=[0.5, 0.3, 0.2, 0.1, 0.05])
    ap.add_argument("--min-len", nargs="+", type=float, default=[6.0, 12.0, 20.0])
    ap.add_argument("--keep", nargs="+", type=int, default=[1, 0])
    ap.add_argument("--wide", nargs="+", type=float, default=[1.0], help="weight of the wide channel in the rescue blend")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    d = Path(args.data_dir)
    labels = {r["ID"]: parse_lines(r.get("geometry")) for r in read_rows(d / "Train.csv", ("ID",))}
    test_mpp = [to_float(r.get("metres_per_pixel"), 0.2953) for r in read_rows(d / "Test.csv", ("ID",))]
    probs, mpps, presence = {}, {}, {}
    for path in args.probs:
        cache = load_probs(path)
        for k, tile in enumerate(cache["ids"]):
            probs[tile], mpps[tile], presence[tile] = cache["probs"][k], float(cache["mpp"][k]), float(cache["presence"][k])
    fold, _ = read_folds(args.folds)
    inside = interior_tiles(probs, read_layout(args.layout), fold)
    keep = [t for t in probs if inside[t]]
    refs = {t: labels[t] for t in keep}
    weights, _ = city_weights({t: mpps[t] for t in keep}, test_mpp)
    w = [weights[t] for t in keep]
    post = PostCfg.from_dict(yaml.safe_load(Path(args.post).read_text()))
    base = probs_to_lines({t: probs[t] for t in keep}, mpps, post, workers=args.workers, presence=presence)
    empty = [t for t in keep if not base[t]]
    print(f"{len(keep)} test-like tiles, {len(empty)} empty after post-processing "
          f"({sum(1 for t in empty if refs[t])} of them have reference roads)")
    base_tiles = {}
    for profile in args.profile:
        _, base_tiles[profile] = score_dataset(base, refs, mpps, cfg=ScoreCfg(profile=profile), workers=args.workers, return_tiles=True)
        s = aggregate([base_tiles[profile][t] for t in keep], ScoreCfg(profile=profile), w)
        print(f"baseline {profile}: {s['score']:.4f} (F1 {s['f1']:.3f}, APLS {s['apls']:.3f} n={s['apls_tiles']}, TOPO {s['topo']:.3f})")
    print("\n| rescue thr | wide weight | min len m | keep | tiles filled | right tile | " + " | ".join(args.profile) + " |")
    print("|---|---|---|---|---|---|" + "---|" * len(args.profile))
    sub_probs = {t: probs[t] for t in empty}
    sub_refs = {t: refs[t] for t in empty}
    for thr, wide, min_len, n_keep in itertools.product(args.thr, args.wide, args.min_len, args.keep):
        cfg = replace(post, rescue_thr=thr, rescue_channel_weights=(wide, 1.0 - wide), rescue_min_len_m=min_len, rescue_keep=n_keep)
        new = probs_to_lines(sub_probs, mpps, cfg, workers=args.workers, presence=presence)
        filled = [t for t in empty if new[t]]
        cells = []
        for profile in args.profile:
            sc = ScoreCfg(profile=profile)
            _, part = score_dataset({t: new[t] for t in filled}, {t: sub_refs[t] for t in filled}, mpps, cfg=sc, return_tiles=True,
                                    workers=args.workers) if filled else (None, {})
            merged = [part.get(t, base_tiles[profile][t]) for t in keep]
            s = aggregate(merged, sc, w)
            cells.append(f"{s['score']:.4f} (APLS {s['apls']:.3f}, F1 {s['f1']:.3f})")
        print(f"| {thr:g} | {wide:g} | {min_len:g} | {n_keep} | {len(filled)} | {sum(1 for t in filled if refs[t])} | " + " | ".join(cells) + " |", flush=True)


if __name__ == "__main__":
    main()
