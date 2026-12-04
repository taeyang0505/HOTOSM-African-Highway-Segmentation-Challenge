"""Estimate the public leaderboard score from validation predictions.

    python -I tools/lb_estimate.py --probs RUN/val_probs.npz [more caches] --post POST.yaml \
        --data-dir DATA/zindi --layout DATA/eda/layout.csv --folds DATA/zindi/folds_spatial.csv

Rows, from naive to leaderboard-like:
  all            every validation tile, plain pooling
  interior       only tiles that do not touch a training tile (test tiles never do)
  interior+city  the same, re-weighted to the test set's city mix  <- the estimate
and the spread to expect from the public board using only ~28% of the test tiles.
Several --profile values score the same predictions with different scorer implementations.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.infer import load_probs  # noqa: E402
from hotroad.io import parse_lines, read_rows, to_float  # noqa: E402
from hotroad.metrics import ScoreCfg, aggregate, score_dataset  # noqa: E402
from hotroad.postprocess import PostCfg, probs_to_lines  # noqa: E402
from hotroad.testlike import (CITIES, bootstrap_public, city_of, city_weights, interior_tiles, read_folds,  # noqa: E402
                              read_layout)


def row(name, s):
    return (f"| {name} | {s['tiles']} | {s['score']:.4f} | {s['f1']:.4f} ({s['precision']:.3f}/{s['recall']:.3f}) | "
            f"{s['apls']:.4f} ({s['apls_tiles']}) | {s['topo']:.4f} ({s['topo_p']:.3f}/{s['topo_r']:.3f}) |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True)
    ap.add_argument("--post")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--profile", nargs="+", default=["raster"])
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--by-fold", action="store_true", help="also print one row per fold (same tile weights)")
    ap.add_argument("--save-tiles", help="write the per-tile results of every profile to this JSON file")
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
    if len(margins) != 1:
        raise SystemExit(f"the caches keep different context margins: {sorted(margins)}")
    margin = margins.pop()
    post = PostCfg.from_dict(yaml.safe_load(Path(args.post).read_text()) if args.post else {})
    have_presence = not all(np.isnan(v) for v in presence.values())
    lines = probs_to_lines(probs, mpps, post, workers=args.workers, presence=presence if have_presence else None,
                           margin=margin, present=present or None)
    refs = {t: labels[t] for t in probs}
    shape = next(iter(probs.values())).shape[-2:]
    size = (shape[0] - 2 * margin, shape[1] - 2 * margin)
    if margin:
        print(f"context caches: {margin} px kept around each tile")

    fold, group = read_folds(args.folds)
    inside = interior_tiles(probs, read_layout(args.layout), fold)
    keep = [t for t in probs if inside[t]]
    weights, share = city_weights({t: mpps[t] for t in keep}, test_mpp)
    print(f"{len(probs)} validation tiles, {len(keep)} do not touch a training tile "
          f"({100 * len(keep) / len(probs):.0f}%); test city mix " + ", ".join(f"{c} {100 * share[c]:.1f}%" for c in CITIES))
    missing = [c for c in CITIES if not any(city_of(mpps[t]) == c for t in keep)]
    if missing:
        print(f"WARNING: no interior validation tiles from {missing}; the estimate ignores those cities")

    saved = {}
    for profile in args.profile:
        cfg = ScoreCfg(profile=profile)
        _, tiles = score_dataset(lines, refs, mpps, size=size, cfg=cfg, workers=args.workers, return_tiles=True)
        saved[profile] = tiles
        print(f"\n### scorer profile: {profile}\n")
        print("| tiles used | n | score | line F1 (P/R) | APLS (tiles) | TOPO (P/R) |\n|---|---|---|---|---|---|")
        print(row("all", aggregate(tiles.values(), cfg)))
        print(row("interior", aggregate([tiles[t] for t in keep], cfg)))
        est = aggregate([tiles[t] for t in keep], cfg, [weights[t] for t in keep])
        print(row("**interior + city mix**", est))
        for c in CITIES:
            part = [tiles[t] for t in keep if city_of(mpps[t]) == c]
            if part:
                print(row(f"interior, {c}", aggregate(part, cfg)))
        if args.by_fold:
            for k in sorted({fold[t] for t in keep if t in fold}):
                part = [t for t in keep if fold.get(t) == k]
                print(row(f"interior + city mix, fold {k}", aggregate([tiles[t] for t in part], cfg, [weights[t] for t in part])))
        boot = bootstrap_public({t: tiles[t] for t in keep}, weights, group,
                                lambda ts, ws: aggregate(ts, cfg, ws), rounds=args.boot)
        print(f"\nleaderboard estimate {est['score']:.4f}; a public board of ~{int(4548 * 0.28)} tiles would scatter "
              f"with sd {boot.std():.4f} (5%..95%: {np.percentile(boot, 5):.4f}..{np.percentile(boot, 95):.4f})")
    if args.save_tiles:
        import json
        out = {"interior": {t: bool(inside[t]) for t in probs}, "weights": {t: float(weights[t]) for t in keep},
               "mpp": {t: mpps[t] for t in probs}, "profiles": saved,
               "pred_len_px": {t: float(sum(np.hypot(*np.diff(np.asarray(ln, dtype=float), axis=0).T).sum() for ln in lines[t])) for t in probs},
               "ref_len_px": {t: float(sum(np.hypot(*np.diff(np.asarray(ln, dtype=float), axis=0).T).sum() for ln in refs[t])) for t in probs}}
        Path(args.save_tiles).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save_tiles).write_text(json.dumps(out), encoding="utf-8")
        print(f"per-tile results -> {args.save_tiles}")


if __name__ == "__main__":
    main()
