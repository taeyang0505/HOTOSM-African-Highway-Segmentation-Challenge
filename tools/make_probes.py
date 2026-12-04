"""Probe submissions: find out which local scorer behaves like the leaderboard.

    # 1) what each local scorer predicts for every probe, measured on test-like validation tiles
    python -I tools/make_probes.py --probs RUN/val_probs.npz --post POST.yaml --data-dir DATA/zindi \
        --layout DATA/eda/layout.csv --folds DATA/zindi/folds_spatial.csv --profile raster vector
    # 2) additionally write the base submission and its probe variants for the test tiles
    ...  --test-probs RUN/test_probs.npz --out-dir DATA/submissions/probes

Submit the base file and one probe file. The leaderboard difference (probe - base) is
then compared with the predicted differences printed here; the profile whose prediction
matches is the one to trust for tuning.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.infer import load_probs  # noqa: E402
from hotroad.io import lines_to_wkt, parse_lines, read_rows, validate_submission, write_submission  # noqa: E402
from hotroad.metrics import ScoreCfg, aggregate, score_dataset  # noqa: E402
from hotroad.postprocess import PostCfg, probs_to_lines  # noqa: E402
from hotroad.probes import PROBES, apply_probe  # noqa: E402
from hotroad.testlike import city_weights, interior_tiles, read_folds, read_layout  # noqa: E402
from hotroad.io import to_float  # noqa: E402


def lines_from_cache(path, post, workers):
    cache = load_probs(path)
    probs = {t: cache["probs"][k] for k, t in enumerate(cache["ids"])}
    mpps = {t: float(cache["mpp"][k]) for k, t in enumerate(cache["ids"])}
    pres = {t: float(cache["presence"][k]) for k, t in enumerate(cache["ids"])}
    use = None if all(np.isnan(v) for v in pres.values()) else pres
    return probs_to_lines(probs, mpps, post, workers=workers, presence=use), mpps, next(iter(probs.values())).shape[-2:]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True, help="validation caches")
    ap.add_argument("--post")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--profile", nargs="+", default=["raster"])
    ap.add_argument("--test-probs", help="test cache; with --out-dir writes base + probe submissions")
    ap.add_argument("--out-dir")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    d = Path(args.data_dir)
    post = PostCfg.from_dict(yaml.safe_load(Path(args.post).read_text()) if args.post else {})
    labels = {r["ID"]: parse_lines(r.get("geometry")) for r in read_rows(d / "Train.csv", ("ID",))}
    test_mpp = [to_float(r.get("metres_per_pixel"), 0.2953) for r in read_rows(d / "Test.csv", ("ID",))]
    lines, mpps, size = {}, {}, None
    for path in args.probs:
        got, m, size = lines_from_cache(path, post, args.workers)
        lines.update(got)
        mpps.update(m)
    fold, _ = read_folds(args.folds)
    inside = interior_tiles(lines, read_layout(args.layout), fold)
    keep = [t for t in lines if inside[t]]
    weights, _ = city_weights({t: mpps[t] for t in keep}, test_mpp)
    w = [weights[t] for t in keep]
    refs = {t: labels[t] for t in keep}
    variants = {"base": {t: lines[t] for t in keep}}
    for name in PROBES:
        variants[name] = apply_probe(name, variants["base"], mpps)

    print(f"predicted on {len(keep)} test-like validation tiles (city-weighted)\n")
    print("| submission | " + " | ".join(f"{p}: score (F1 / APLS / TOPO)" for p in args.profile) + " |")
    print("|---|" + "---|" * len(args.profile))
    base = {}
    for name, pred in variants.items():
        cells = []
        for profile in args.profile:
            cfg = ScoreCfg(profile=profile)
            _, tiles = score_dataset(pred, refs, mpps, size=size, cfg=cfg, workers=args.workers, return_tiles=True)
            s = aggregate([tiles[t] for t in keep], cfg, w)
            base.setdefault(profile, s["score"])
            delta = "" if name == "base" else f" [{s['score'] - base[profile]:+.4f}]"
            cells.append(f"{s['score']:.4f}{delta} ({s['f1']:.3f} / {s['apls']:.3f} / {s['topo']:.3f})")
        print(f"| {name} | " + " | ".join(cells) + " |")

    if args.test_probs and args.out_dir:
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        test_lines, test_mpps, test_size = lines_from_cache(args.test_probs, post, args.workers)
        order = [r["ID"] for r in read_rows(d / "SampleSubmission.csv", ("ID",))]
        files = {"base": test_lines, **{n: apply_probe(n, test_lines, test_mpps) for n in PROBES}}
        for name, pred in files.items():
            path = out / f"probe_{name}.csv"
            write_submission(path, order, [lines_to_wkt(pred[i], post.ndigits) for i in order])
            print(f"wrote {path}: {validate_submission(path, d / 'SampleSubmission.csv', size=test_size)}")


if __name__ == "__main__":
    main()
