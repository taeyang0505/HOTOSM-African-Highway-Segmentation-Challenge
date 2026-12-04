"""Tune post-processing on cached validation probabilities against the local leaderboard metric.

    python tools/tune_post.py --probs runs/a/val_probs.npz --data-dir data/zindi \
        --trials 150 --workers 8 --out configs/post_a.yaml

Random search around the current best (coordinate-wise perturbation), because the
parameters interact (threshold x spur length x bridging) and the objective is not smooth.
Several caches can be given to tune one setting across folds.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.infer import load_probs  # noqa: E402
from hotroad.io import parse_lines, read_rows  # noqa: E402
from hotroad.io import to_float  # noqa: E402
from hotroad.metrics import ScoreCfg, aggregate, score_dataset  # noqa: E402
from hotroad.postprocess import PostCfg, probs_to_lines  # noqa: E402
from hotroad.testlike import city_weights, interior_tiles, read_folds, read_layout  # noqa: E402

# name: (low, high, kind)
SPACE = {
    "thr": (0.2, 0.7, "float"),
    "thr_low": (0.0, 0.3, "float"),
    "close_px": (0.0, 3.0, "float"),
    "spur_m": (0.0, 12.0, "float"),
    "min_len_m": (0.0, 60.0, "float"),
    "min_len_border_m": (0.0, 6.0, "float"),
    "bridge_m": (0.0, 24.0, "float"),
    "bridge_angle": (15.0, 70.0, "float"),
    "bridge_prob": (0.0, 0.4, "float"),
    "border_px": (0.0, 16.0, "float"),
    "smooth_px": (0.0, 8.0, "float"),
    "simplify_px": (0.1, 2.5, "float"),
    "gate_presence": (0.0, 0.6, "float"),
    "tile_min_len_m": (0.0, 40.0, "float"),
    "upscale": (1, 2, "int"),
    "junction_near_m": (0.0, 8.0, "float"),
    "junction_move_m": (2.0, 10.0, "float"),
    "junction_far_m": (8.0, 24.0, "float"),
    "channel_mix": (0.0, 1.0, "mix"),     # share of the narrow "core" channel: channel_weights = [1 - m, m]
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--csv", default="Train.csv")
    ap.add_argument("--origin", default="corner")
    ap.add_argument("--start", help="YAML with PostCfg overrides to start from")
    ap.add_argument("--score", help="YAML with ScoreCfg overrides")
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--freeze", nargs="*", default=[], help="parameters to leave untouched")
    ap.add_argument("--layout", help="layout.csv: with --folds, tune only on test-like tiles, city-weighted")
    ap.add_argument("--folds")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    labels = {r["ID"]: parse_lines(r.get("geometry"), args.origin) for r in read_rows(Path(args.data_dir) / args.csv, ("ID",))}
    probs, mpps, presence, present, margins = {}, {}, {}, {}, set()
    for path in args.probs:
        cache = load_probs(path)
        margins.add(cache["margin"])
        for k, tile in enumerate(cache["ids"]):
            probs[tile] = cache["probs"][k]
            mpps[tile] = float(cache["mpp"][k])
            presence[tile] = float(cache["presence"][k])
            if cache["present"] is not None:
                present[tile] = cache["present"][k]
    if len(margins) != 1:
        raise SystemExit(f"the caches keep different context margins: {sorted(margins)}")
    margin = margins.pop()
    refs = {tile: labels[tile] for tile in probs}
    shape = next(iter(probs.values())).shape[-2:]
    size = (shape[0] - 2 * margin, shape[1] - 2 * margin)
    score_cfg = ScoreCfg(**(yaml.safe_load(Path(args.score).read_text()) if args.score else {}))
    have_presence = not all(np.isnan(v) for v in presence.values())

    weights = None
    if args.layout and args.folds:
        inside = interior_tiles(probs, read_layout(args.layout), read_folds(args.folds)[0])
        probs = {t: v for t, v in probs.items() if inside[t]}
        refs = {t: refs[t] for t in probs}
        test_mpp = [to_float(r.get("metres_per_pixel"), 0.2953) for r in read_rows(Path(args.data_dir) / "Test.csv", ("ID",))]
        weights, _ = city_weights({t: mpps[t] for t in probs}, test_mpp)
        print(f"tuning on {len(probs)} test-like tiles, weighted to the test city mix")

    def evaluate(params: dict) -> dict:
        cfg = PostCfg.from_dict(params)
        lines = probs_to_lines(probs, mpps, cfg, workers=args.workers, presence=presence if have_presence else None,
                               margin=margin, present=present or None)
        if weights is None:
            return score_dataset(lines, refs, mpps, size=size, cfg=score_cfg, workers=args.workers)
        _, tiles = score_dataset(lines, refs, mpps, size=size, cfg=score_cfg, workers=args.workers, return_tiles=True)
        order = list(tiles)
        return aggregate([tiles[t] for t in order], score_cfg, [weights[t] for t in order])

    best = PostCfg.from_dict(yaml.safe_load(Path(args.start).read_text()) if args.start else {}).to_dict()
    best_score = evaluate(best)
    print(f"start: score={best_score['score']:.4f} f1={best_score['f1']:.4f} apls={best_score['apls']:.4f} topo={best_score['topo']:.4f}")
    rng = np.random.default_rng(args.seed)
    n_channels = next(iter(probs.values())).shape[0]
    names = [n for n in SPACE if n not in args.freeze and (n != "gate_presence" or have_presence)
             and (n != "channel_mix" or n_channels > 1)]
    for trial in range(args.trials):
        cand = dict(best)
        for name in rng.choice(names, size=int(rng.integers(1, 4)), replace=False):
            lo, hi, kind = SPACE[name]
            if kind == "mix":
                current = cand["channel_weights"][1] / max(sum(cand["channel_weights"]), 1e-9) if len(cand["channel_weights"]) > 1 else 0.0
                m = float(rng.uniform(lo, hi)) if trial < args.trials // 3 else float(np.clip(current + rng.normal(0, 0.15), lo, hi))
                cand["channel_weights"] = [round(1.0 - m, 3), round(m, 3)]
            elif kind == "int":
                cand[name] = int(rng.integers(lo, hi + 1))
            elif trial < args.trials // 3:                      # explore widely first
                cand[name] = float(rng.uniform(lo, hi))
            else:                                               # then refine around the best
                cand[name] = float(np.clip(cand[name] + rng.normal(0, 0.12 * (hi - lo)), lo, hi))
        if cand["thr_low"] >= cand["thr"]:
            cand["thr_low"] = 0.0
        score = evaluate(cand)
        if score["score"] > best_score["score"] + 1e-5:
            changed = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in cand.items() if cand[k] != best[k]}
            best, best_score = cand, score
            print(f"[{trial:03d}] score={score['score']:.4f} f1={score['f1']:.4f} apls={score['apls']:.4f} "
                  f"topo={score['topo']:.4f}  {changed}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    clean = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in best.items()}
    out.write_text(yaml.safe_dump(clean, sort_keys=False), encoding="utf-8")
    print(f"best score {best_score['score']:.4f} -> {out}")


if __name__ == "__main__":
    main()
