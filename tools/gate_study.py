"""How much do the tile-level gates (presence probability, minimum road length) cost or gain?

    python -I tools/gate_study.py --probs F0/val_tta.npz F1/val_tta.npz ... --post POST.yaml \
        --data-dir DATA/zindi --layout DATA/eda/layout.csv --folds DATA/zindi/folds_spatial.csv

The post-processing is run once with both gates off; every gate setting is then just a choice,
per tile, between that result and an empty prediction, so a whole grid costs one scoring pass.
Also prints the oracle gate (empty exactly where the reference is empty), the ceiling for any
tile classifier.
"""
from __future__ import annotations

import argparse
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


def length_m(lines, mpp: float) -> float:
    return float(sum(np.hypot(*np.diff(np.asarray(ln, dtype=float), axis=0).T).sum() for ln in lines) * mpp)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--profile", nargs="+", default=["raster", "vector"])
    ap.add_argument("--presence", nargs="+", type=float, default=[0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4])
    ap.add_argument("--min-len", nargs="+", type=float, default=[0.0, 3.0, 6.0, 9.0, 12.5, 16.0, 20.0, 30.0])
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
    probs = {t: probs[t] for t in keep}
    refs = {t: labels[t] for t in keep}
    weights, _ = city_weights({t: mpps[t] for t in keep}, test_mpp)
    w = [weights[t] for t in keep]
    size = next(iter(probs.values())).shape[-2:]

    post = PostCfg.from_dict(yaml.safe_load(Path(args.post).read_text()))
    open_post = replace(post, gate_presence=0.0, tile_min_len_m=0.0)
    lines = probs_to_lines(probs, mpps, open_post, workers=args.workers)
    plen = {t: length_m(lines[t], mpps[t]) for t in keep}
    nothing = {t: [] for t in keep}
    ref_empty = {t: len(refs[t]) == 0 for t in keep}
    print(f"{len(keep)} test-like tiles; ungated prediction is empty on {sum(1 for t in keep if not lines[t])}, "
          f"reference is empty on {sum(ref_empty.values())}")
    for name, lo, hi in (("reference empty", True, None), ("reference has roads", False, None)):
        sel = [t for t in keep if ref_empty[t] == lo]
        pres = np.array([presence[t] for t in sel])
        has = np.array([plen[t] > 0 for t in sel])
        print(f"  {name}: {len(sel)} tiles, prediction non-empty on {int(has.sum())}; presence quantiles "
              + " ".join(f"{q:.0%}:{np.quantile(pres, q):.3f}" for q in (0.05, 0.25, 0.5, 0.75, 0.95)))

    for profile in args.profile:
        cfg = ScoreCfg(profile=profile)
        _, full = score_dataset(lines, refs, mpps, size=size, cfg=cfg, workers=args.workers, return_tiles=True)
        _, void = score_dataset(nothing, refs, mpps, size=size, cfg=cfg, workers=args.workers, return_tiles=True)

        def score(drop) -> dict:
            return aggregate([void[t] if drop(t) else full[t] for t in keep], cfg, w)

        def fmt(s) -> str:
            return f"{s['score']:.4f} (F1 {s['f1']:.3f} P{s['precision']:.3f}/R{s['recall']:.3f}, APLS {s['apls']:.3f} n={s['apls_tiles']}, TOPO {s['topo']:.3f})"

        print(f"\n### scorer profile: {profile}\n")
        print("no gate            :", fmt(score(lambda t: False)))
        print("configured gate    :", fmt(score(lambda t: presence[t] < post.gate_presence or plen[t] < post.tile_min_len_m)))
        print("oracle gate        :", fmt(score(lambda t: ref_empty[t])))
        print("\nscore by gate (rows: presence threshold, columns: minimum tile road length in metres)\n")
        print("| presence \\ min len | " + " | ".join(f"{m:g}" for m in args.min_len) + " |")
        print("|---|" + "---|" * len(args.min_len))
        best = (-1.0, None)
        for g in args.presence:
            cells = []
            for m in args.min_len:
                s = score(lambda t, g=g, m=m: presence[t] < g or plen[t] < m)["score"]
                cells.append(f"{s:.4f}")
                if s > best[0]:
                    best = (s, (g, m))
            print(f"| {g:g} | " + " | ".join(cells) + " |")
        print(f"\nbest: presence < {best[1][0]:g} or length < {best[1][1]:g} m -> {best[0]:.4f}")


if __name__ == "__main__":
    main()
