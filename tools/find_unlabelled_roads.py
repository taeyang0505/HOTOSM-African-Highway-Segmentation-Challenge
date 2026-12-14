"""Roads the out-of-fold model draws confidently where the training label has no road ("missing labels").

    python -I tools/find_unlabelled_roads.py --probs runs/oof_r1_ctxp/f*.npz --post configs/post_ctx_v4.yaml \
        --data-dir DATA/zindi --out DATA/zindi/Train_unlabelled_roads.csv [--far-m 4 --min-len-m 10 --min-prob 0.6]

Why: a visual check of fold 0 (2026-12-11) found that 18 of 24 lines the model draws without a label are real roads
the mappers left out, so training calls those roads "background" and teaches the model to skip similar ones.
Each tile's prediction comes from a model that never saw that tile. Output: one MULTILINESTRING per training tile
(EMPTY when none) in tile pixels; RoadDataset uses it (aux.ignore_csv) to leave background near these lines out of
the band losses. Labels themselves are not changed, and validation/LB keep the original lines.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import yaml


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--far-m", type=float, default=4.0, help="a predicted point counts as unlabelled beyond this distance")
    ap.add_argument("--min-len-m", type=float, default=10.0)
    ap.add_argument("--min-prob", type=float, default=0.6, help="mean wide-channel probability along the piece")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from shapely.geometry import LineString, MultiLineString
    from hotroad.infer import load_probs
    from hotroad.io import parse_lines, read_rows
    from hotroad.postprocess import PostCfg, probs_to_lines

    d = Path(args.data_dir)
    labels = {r["ID"]: parse_lines(r.get("geometry")) for r in read_rows(d / "Train.csv", ("ID",))}
    post = PostCfg.from_dict(yaml.safe_load(Path(args.post).read_text()))
    probs, mpps, present, margin = {}, {}, {}, 0
    for path in args.probs:
        c = load_probs(path)
        margin = c["margin"]
        for k, t in enumerate(c["ids"]):
            probs[t], mpps[t] = c["probs"][k], float(c["mpp"][k])
            if c["present"] is not None:
                present[t] = c["present"][k]
    lines = probs_to_lines(probs, mpps, post, workers=args.workers, margin=margin, present=present or None)

    out, n_pieces, metres = {}, 0, 0.0
    for t in probs:
        mpp = mpps[t]
        lab = [LineString(np.asarray(l, float)) for l in labels.get(t, []) if len(l) >= 2]
        lab = MultiLineString(lab) if lab else None
        wide = probs[t][0].astype(np.float32) / 255.0
        pieces = []
        for ln in lines.get(t, []):
            ln = np.asarray(ln, float)
            if len(ln) < 2:
                continue
            g = LineString(ln)
            n = max(int(g.length / 1.0), 2)
            pts = np.array([g.interpolate(s).coords[0] for s in np.linspace(0, g.length, n)])
            if lab is None:
                far = np.ones(n, bool)
            else:
                from shapely.geometry import Point
                far = np.array([lab.distance(Point(p)) * mpp > args.far_m for p in pts])
            # contiguous runs of far points
            k = 0
            while k < n:
                if not far[k]:
                    k += 1
                    continue
                j = k
                while j + 1 < n and far[j + 1]:
                    j += 1
                run = pts[k:j + 1]
                if len(run) >= 2:
                    seg_len = float(np.linalg.norm(np.diff(run, axis=0), axis=1).sum()) * mpp
                    xi = np.clip(run[:, 0].astype(int), 0, 255) + margin
                    yi = np.clip(run[:, 1].astype(int), 0, 255) + margin
                    if seg_len >= args.min_len_m and float(wide[yi, xi].mean()) >= args.min_prob:
                        pieces.append(run)
                        metres += seg_len
                k = j + 1
        n_pieces += len(pieces)
        out[t] = pieces

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ID", "geometry"])
        for t in sorted(out):
            p = out[t]
            wkt = "MULTILINESTRING EMPTY" if not p else "MULTILINESTRING (" + ", ".join(
                "(" + ", ".join(f"{x:.2f} {y:.2f}" for x, y in r) + ")" for r in p) + ")"
            w.writerow([t, wkt])
    tiles = sum(1 for p in out.values() if p)
    print(f"{len(out)} tiles, {tiles} with unlabelled roads, {n_pieces} pieces, {metres:.0f} m", flush=True)


if __name__ == "__main__":
    main()
