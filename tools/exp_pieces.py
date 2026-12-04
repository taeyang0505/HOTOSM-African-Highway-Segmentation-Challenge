"""The road pieces post-processing throws away: how many are real, and can a small model pick them?

    python -I tools/exp_pieces.py --probs runs/oof_r1_ctxp/f*.npz --post configs/post_ctx_v4.yaml --data-dir DATA/zindi \
        --layout DATA/eda/layout.csv --folds DATA/zindi/folds_spatial.csv --cache pieces.pkl

Three rules of hotroad.postprocess remove whole connected pieces: shorter than min_len_m without touching the window
border ("short"), a tile with less road than tile_min_len_m ("tile"), tile-presence under gate_presence ("gate").
1. census: pieces by rule, and how many lie on a label (at least half of their pixels within 4 px of a label line);
2. oracle: add back every piece that lies on a label (uses the labels - the ceiling);
3. selector: boosted trees on what is known without labels (length, probabilities along the piece, tile presence, how
   much road the tile already has, distance to it ...), trained on the other folds, pieces kept above a cut-off.
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.infer import load_probs  # noqa: E402
from hotroad.io import parse_lines, read_rows, to_float  # noqa: E402
from hotroad.metrics import ScoreCfg, aggregate, score_dataset  # noqa: E402
from hotroad.par import worker_pool  # noqa: E402
from hotroad.postprocess import PostCfg, dropped_pieces, prob_to_lines  # noqa: E402
from hotroad.scorer_raster import draw_mask  # noqa: E402
from hotroad.testlike import city_weights, interior_tiles, read_folds, read_layout  # noqa: E402

FEATURES = ("len_m", "n_lines", "border", "p_narrow", "p_low", "p_wide", "rule", "gated", "tile_short", "presence",
            "kept_len_m", "d_kept_m", "n_pieces", "mpp", "straight")
RULES = {"short": 0, "tile": 1, "gate": 2}


def _job(args):
    key, prob, mpp, cfg, presence, margin, present = args
    return key, prob_to_lines(prob, mpp, cfg, presence, margin, present), dropped_pieces(prob, mpp, cfg, presence, margin, present)


def load(args, post):
    cache = Path(args.cache) if args.cache else None
    if cache and cache.is_file():
        return pickle.loads(cache.read_bytes())
    d = Path(args.data_dir)
    labels = {r["ID"]: parse_lines(r.get("geometry")) for r in read_rows(d / "Train.csv", ("ID",))}
    test_mpp = [to_float(r.get("metres_per_pixel"), 0.2953) for r in read_rows(d / "Test.csv", ("ID",))]
    probs, mpps, pres, present, margin = {}, {}, {}, {}, 0
    for path in args.probs:
        c = load_probs(path)
        margin = int(c["margin"])
        for i, t in enumerate(c["ids"]):
            probs[t], mpps[t], pres[t] = c["probs"][i], float(c["mpp"][i]), float(c["presence"][i])
            if c["present"] is not None:
                present[t] = c["present"][i]
    fold_of = read_folds(args.folds)[0]
    inside = interior_tiles(probs, read_layout(args.layout), fold_of)
    keep = [t for t in probs if inside[t]]
    jobs = [(t, probs[t], mpps[t], post, pres.get(t), margin, present.get(t)) for t in keep]
    with worker_pool(args.workers) as pool:
        done = pool.map(_job, jobs, chunksize=16)
    w, _ = city_weights({t: mpps[t] for t in keep}, test_mpp)
    out = {"pred": {t: ln for t, ln, _ in done}, "pieces": {t: pc for t, _, pc in done}, "refs": {t: labels[t] for t in keep},
           "mpps": {t: mpps[t] for t in keep}, "w": {t: w[t] for t in keep}, "presence": {t: pres[t] for t in keep},
           "fold": {t: int(fold_of[t]) for t in keep}}
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(pickle.dumps(out))
    return out


def length_px(lines) -> float:
    return float(sum(np.hypot(*np.diff(np.asarray(ln, dtype=float), axis=0).T).sum() for ln in lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--cache")
    ap.add_argument("--cuts", type=float, nargs="+", default=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    post = PostCfg.from_dict(yaml.safe_load(open(args.post)))
    data = load(args, post)
    pred, pieces, refs, mpps, w = data["pred"], data["pieces"], data["refs"], data["mpps"], data["w"]
    keep = list(pred)
    cfg = ScoreCfg(profile="lb")

    def score(lines):
        _, tiles = score_dataset(lines, refs, mpps, cfg=cfg, workers=args.workers, return_tiles=True)
        return aggregate([tiles[t] for t in keep], cfg, [w[t] for t in keep])

    # ---- one row per piece ---------------------------------------------------
    rows, where = [], []                                     # features + (good, weight, fold, label empty), (tile, index)
    for t in keep:
        if not pieces[t]:
            continue
        ref = draw_mask(refs[t], 256, 256)
        d_ref = ndimage.distance_transform_edt(~ref) if ref.any() else np.full((256, 256), 1e9)
        main = draw_mask(pred[t], 256, 256)
        d_main = ndimage.distance_transform_edt(~main) if main.any() else np.full((256, 256), 1e9)
        kept_len = length_px(pred[t]) * mpps[t]
        for k, pc in enumerate(pieces[t]):
            pm = draw_mask(pc["lines"], 256, 256)
            if not pm.any():
                continue
            on_label = float((d_ref[pm] <= 4.0).mean())
            longest = max(pc["lines"], key=lambda ln: length_px([ln]))
            chord = float(np.hypot(*(np.asarray(longest[-1]) - np.asarray(longest[0]))))
            feat = [pc["len_m"], pc["n_lines"], float(pc["border"]), pc["p_narrow"], pc["p_low"], pc["p_wide"], RULES[pc["rule"]],
                    float(pc["gated"]), float(pc["tile_short"]), data["presence"][t], kept_len,
                    min(float(d_main[pm].min()) * mpps[t], 80.0), len(pieces[t]), mpps[t], chord / max(length_px([longest]), 1e-6)]
            rows.append(feat + [on_label, w[t], data["fold"][t], float(not ref.any())])
            where.append((t, k))
    A = np.array(rows, dtype=np.float64)
    X, on_label, wt, fold, empty = A[:, :len(FEATURES)], A[:, -4], A[:, -3], A[:, -2].astype(int), A[:, -1] > 0
    good = on_label >= 0.5
    print(f"{len(keep)} tiles, {len(A)} discarded pieces ({wt.sum():.0f} weighted)")
    print(f"{'rule':8s} {'pieces':>8s} {'on a label':>11s} {'label tile empty':>17s} {'median m':>9s} {'total km':>9s} {'km on a label':>14s}")
    for name, code in RULES.items():
        m = X[:, 6] == code
        if m.any():
            print(f"{name:8s} {wt[m].sum():8.0f} {100 * (wt[m] * good[m]).sum() / wt[m].sum():10.1f}% {100 * (wt[m] * empty[m]).sum() / wt[m].sum():16.1f}% "
                  f"{np.median(X[m, 0]):9.1f} {(wt[m] * X[m, 0]).sum() / 1000:9.1f} {(wt[m] * X[m, 0] * good[m]).sum() / 1000:14.1f}")
    sys.stdout.flush()

    def with_pieces(pick):
        lines = {t: list(pred[t]) for t in keep}
        for (t, k), use in zip(where, pick):
            if use:
                lines[t] = lines[t] + list(pieces[t][k]["lines"])
        return lines

    base = score(pred)
    def show(name, s, n):
        print(f"{name:44s} {s['score']:.4f}  F1 {s['f1']:.4f} (P {s['precision']:.3f} / R {s['recall']:.3f})  APLS {s['apls']:.4f}  "
              f"TOPO {s['topo']:.4f}   {s['score'] - base['score']:+.4f}  [{n} pieces]", flush=True)
    show("current", base, 0)
    show("oracle: + every piece on a label", score(with_pieces(good)), int(good.sum()))
    show("no selection: + every piece", score(with_pieces(np.ones(len(A), bool))), len(A))

    # ---- selector --------------------------------------------------------------
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    oof = np.zeros(len(A))
    for k in sorted(set(fold)):
        tr, te = fold != k, fold == k
        model = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=300, l2_regularization=1.0,
                                               min_samples_leaf=20).fit(X[tr], good[tr], sample_weight=wt[tr])
        oof[te] = model.predict_proba(X[te])[:, 1]
    print(f"\nselector (boosted trees, trained on the other folds): AUC {roc_auc_score(good, oof, sample_weight=wt):.3f}; "
          f"{100 * np.average(good, weights=wt):.1f}% of the pieces lie on a label")
    for cut in args.cuts:
        pick = oof >= cut
        if pick.any():
            show(f"+ pieces with selector >= {cut:.2f} (precision {100 * (wt[pick] * good[pick]).sum() / wt[pick].sum():.0f}%)",
                 score(with_pieces(pick)), int(pick.sum()))
    if args.cache:
        np.save(Path(args.cache).with_name(Path(args.cache).stem + "_rows.npy"), np.c_[A, oof])


if __name__ == "__main__":
    main()
