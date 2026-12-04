"""Score a grid of post-processing settings on cached validation probabilities.

    python -I tools/scan_post.py --probs oof/f*.npz --post POST.yaml --data-dir DATA/zindi \
        --layout DATA/eda/layout.csv --folds DATA/zindi/folds_spatial.csv \
        --set thr=0.35,0.4,0.45 --set tile_min_len_m=12.5,5,0 [--profile vector raster]

Every combination of the --set values is applied on top of POST.yaml and scored on the test-like
tiles with the test city mix (the same estimate as tools/lb_estimate.py). Works for plain and for
context caches.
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


def parse_value(text: str):
    if text.startswith("[") or ":" in text:                    # e.g. [0.2,0.8] for channel weights (use ; between list items)
        return tuple(float(v) for v in text.strip("[]").replace(";", ",").split(","))
    try:
        return int(text)
    except ValueError:
        return float(text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="NAME=V1,V2,...")
    ap.add_argument("--profile", nargs="+", default=["vector"])
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    d = Path(args.data_dir)
    labels = {r["ID"]: parse_lines(r.get("geometry")) for r in read_rows(d / "Train.csv", ("ID",))}
    test_mpp = [to_float(r.get("metres_per_pixel"), 0.2953) for r in read_rows(d / "Test.csv", ("ID",))]
    probs, mpps, presence, present, margins = {}, {}, {}, {}, set()
    for path in args.probs:
        cache = load_probs(path)
        margins.add(cache["margin"])
        for k, tile in enumerate(cache["ids"]):
            probs[tile], mpps[tile], presence[tile] = cache["probs"][k], float(cache["mpp"][k]), float(cache["presence"][k])
            if cache["present"] is not None:
                present[tile] = cache["present"][k]
    margin = margins.pop() if len(margins) == 1 else None
    if margin is None:
        raise SystemExit("the caches keep different context margins")
    fold, _ = read_folds(args.folds)
    inside = interior_tiles(probs, read_layout(args.layout), fold)
    keep = [t for t in probs if inside[t]]
    probs = {t: probs[t] for t in keep}
    refs = {t: labels[t] for t in keep}
    weights, _ = city_weights({t: mpps[t] for t in keep}, test_mpp)
    w = [weights[t] for t in keep]
    have_presence = not all(np.isnan(presence[t]) for t in keep)
    base = PostCfg.from_dict(yaml.safe_load(Path(args.post).read_text()))
    names, grids = [], []
    for item in args.set:
        name, values = item.split("=", 1)
        names.append(name)
        grids.append([parse_value(v) for v in values.split(",")] if not values.startswith("[") else
                     [parse_value(v) for v in values.split("|")])
    print(f"{len(keep)} test-like tiles, context margin {margin}; base {args.post}")
    print("| " + " | ".join(names) + " | " + " | ".join(f"{p} (F1 / APLS / TOPO)" for p in args.profile) + " |")
    print("|" + "---|" * (len(names) + len(args.profile)))
    for combo in itertools.product(*grids) if grids else [()]:
        cfg = replace(base, **dict(zip(names, combo)))
        lines = probs_to_lines(probs, mpps, cfg, workers=args.workers, presence=presence if have_presence else None,
                               margin=margin, present=present or None)
        cells = []
        for profile in args.profile:
            sc = ScoreCfg(profile=profile)
            _, tiles = score_dataset(lines, refs, mpps, cfg=sc, workers=args.workers, return_tiles=True)
            s = aggregate([tiles[t] for t in keep], sc, w)
            cells.append(f"{s['score']:.4f} ({s['f1']:.3f} / {s['apls']:.3f} / {s['topo']:.3f})")
        print("| " + " | ".join(str(v) for v in combo) + " | " + " | ".join(cells) + " |", flush=True)


if __name__ == "__main__":
    main()
