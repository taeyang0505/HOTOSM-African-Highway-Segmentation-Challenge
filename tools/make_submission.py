"""Probability caches -> post-processing -> submission.csv (validated against the sample).

    python tools/make_submission.py --probs probs/test_a.npz probs/test_b.npz \
        --data-dir data/zindi --post configs/post.yaml --out submissions/sub_001.csv

With --truth (a CSV that has geometry for the same IDs) it also prints the local score,
which is how the synthetic end-to-end test checks the whole chain.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.infer import load_probs  # noqa: E402
from hotroad.io import lines_to_wkt, parse_lines, read_rows, to_float, validate_submission, write_submission  # noqa: E402
from hotroad.metrics import ScoreCfg, score_dataset  # noqa: E402
from hotroad.postprocess import PostCfg, probs_to_lines  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True)
    ap.add_argument("--weights", nargs="*", type=float)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--sample", default="SampleSubmission.csv")
    ap.add_argument("--post", help="YAML with PostCfg overrides")
    ap.add_argument("--origin", default="corner", choices=["corner", "center"])
    ap.add_argument("--truth", help="optional CSV with reference geometry, for a local score")
    ap.add_argument("--fallback", nargs="*", default=[],
                    help="plain tile caches (averaged) for tiles that had no neighbour at all in a context cache")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    weights = args.weights or [1.0] * len(args.probs)
    if len(weights) != len(args.probs):
        raise SystemExit("--weights must match --probs")
    ids, total, pres, mpp, margin, present = None, None, None, None, 0, None
    for path, weight in zip(args.probs, weights):
        cache = load_probs(path)
        probs = cache["probs"].astype(np.float32) / 255.0 * weight
        if ids is None:
            ids, total, mpp = cache["ids"], probs, cache["mpp"]
            pres = cache["presence"] * weight
            margin, present = cache["margin"], cache["present"]
        else:
            if cache["ids"] != ids:
                raise SystemExit(f"{path}: tile order differs from the first cache")
            if cache["margin"] != margin or probs.shape != total.shape:
                raise SystemExit(f"{path}: context margin or shape differs from the first cache")
            total += probs
            pres = pres + cache["presence"] * weight
    total /= sum(weights)
    pres = pres / sum(weights)

    post = PostCfg.from_dict(yaml.safe_load(Path(args.post).read_text()) if args.post else {})
    mpps = {i: float(m) for i, m in zip(ids, mpp)}
    presence = None if np.isnan(pres).all() else {i: float(p) for i, p in zip(ids, pres)}
    alone = set()
    if margin and present is not None and args.fallback:
        alone = {i for k, i in enumerate(ids) if int(np.asarray(present[k]).sum()) <= 1}     # only the tile itself
    lines = probs_to_lines({i: total[k] for k, i in enumerate(ids) if i not in alone}, mpps, post, workers=args.workers,
                           presence=presence, margin=margin,
                           present=None if present is None else {i: present[k] for k, i in enumerate(ids)})
    if alone:
        plain, plain_pres = None, None
        for path in args.fallback:
            cache = load_probs(path)
            index = {i: k for k, i in enumerate(cache["ids"])}
            pick = np.array([index[i] for i in sorted(alone)])
            part = cache["probs"][pick].astype(np.float32) / 255.0
            plain = part if plain is None else plain + part
            plain_pres = cache["presence"][pick] if plain_pres is None else plain_pres + cache["presence"][pick]
        plain /= len(args.fallback)
        plain_pres = plain_pres / len(args.fallback)
        lines.update(probs_to_lines({i: plain[k] for k, i in enumerate(sorted(alone))}, mpps, post, workers=0,
                                    presence=None if np.isnan(plain_pres).all() else
                                    {i: float(plain_pres[k]) for k, i in enumerate(sorted(alone))}))
        print(f"{len(alone)} tiles without any neighbour were post-processed from the plain caches")

    sample_path = Path(args.data_dir) / args.sample
    order = [r["ID"] for r in read_rows(sample_path, ("ID",))]
    missing = [i for i in order if i not in lines]
    if missing:
        raise SystemExit(f"{len(missing)} sample IDs have no prediction, e.g. {missing[:3]}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_submission(out, order, [lines_to_wkt(lines[i], post.ndigits, args.origin) for i in order])
    size = (total.shape[-2] - 2 * margin, total.shape[-1] - 2 * margin)
    stats = validate_submission(out, sample_path, size=size, max_vertices=post.max_vertices)
    print(f"wrote {out}: {json.dumps(stats)}")

    if args.truth:
        truth = read_rows(args.truth, ("ID", "geometry"))
        refs = {r["ID"]: parse_lines(r["geometry"], args.origin) for r in truth if r["ID"] in lines}
        ref_mpp = {r["ID"]: to_float(r.get("metres_per_pixel"), mpps[r["ID"]]) for r in truth if r["ID"] in lines}
        score = score_dataset(lines, refs, ref_mpp, size=size, cfg=ScoreCfg(), workers=args.workers)
        print("local score: " + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in score.items()))


if __name__ == "__main__":
    main()
