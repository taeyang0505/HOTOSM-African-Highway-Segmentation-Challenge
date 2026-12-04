"""Which tiles carry each of the three metrics, and where is the score lost?

    python -I tools/eda_metric/tile_anatomy.py --probs CACHE.npz [...] --post configs/post_ctx_v4.yaml --out DATA/eda/metric/anatomy_NAME

Line F1 and TOPO are pooled over all tiles (pixels / holes), APLS is a plain mean over the tiles where it is defined.
So a tile's weight is its label length for line F1, roughly (number of label nodes)^2 for TOPO, and 1 for APLS.
Prints how concentrated each metric is, the loss per tile class, and saves the per-tile table (<out>.json).
"""
from __future__ import annotations

import argparse
import os
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hotroad.infer import load_probs  # noqa: E402
from hotroad.io import parse_lines, read_rows, to_float  # noqa: E402
from hotroad.metrics import ScoreCfg, aggregate, score_dataset  # noqa: E402
from hotroad.par import worker_pool  # noqa: E402
from hotroad.postprocess import PostCfg, probs_to_lines  # noqa: E402
from hotroad.scorer_raster import draw_mask, drop_small_fragments, mask_to_graph  # noqa: E402
from hotroad.testlike import city_weights, interior_tiles, read_folds, read_layout  # noqa: E402

DATA = Path(os.environ.get("HOTROAD_DATA") or (Path.home() / "대회_data" / "HOTOSM"))      # the pod sets HOTROAD_DATA


def _nodes(args):
    tile, lines = args
    ref = draw_mask(lines, 256, 256)
    g = mask_to_graph(drop_small_fragments(ref, 0.25, 5.0), 0.25)
    return tile, int(len(g.xy)), int(ref.sum())


def load_all(paths, post_path, workers):
    labels = {r["ID"]: parse_lines(r.get("geometry")) for r in read_rows(DATA / "zindi/Train.csv", ("ID",))}
    test_mpp = [to_float(r.get("metres_per_pixel"), 0.2953) for r in read_rows(DATA / "zindi/Test.csv", ("ID",))]
    probs, mpps, presence, present, margin = {}, {}, {}, {}, 0
    for path in paths:
        c = load_probs(path)
        margin = int(c["margin"])
        for k, t in enumerate(c["ids"]):
            probs[t], mpps[t], presence[t] = c["probs"][k], float(c["mpp"][k]), float(c["presence"][k])
            if c["present"] is not None:
                present[t] = c["present"][k]
    fold, _ = read_folds(DATA / "zindi/folds_spatial.csv")
    inside = interior_tiles(probs, read_layout(DATA / "eda/layout.csv"), fold)
    keep = [t for t in probs if inside[t]]
    weights, _ = city_weights({t: mpps[t] for t in keep}, test_mpp)
    return labels, probs, mpps, presence, present, margin, keep, weights


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    labels, probs, mpps, presence, present, margin, keep, weights = load_all(args.probs, args.post, args.workers)
    post = PostCfg.from_dict(yaml.safe_load(Path(args.post).read_text()))
    lines = probs_to_lines({t: probs[t] for t in keep}, mpps, post, workers=args.workers,
                           presence={t: presence[t] for t in keep}, margin=margin, present=present or None)
    refs = {t: labels[t] for t in keep}
    cfg = ScoreCfg(profile="lb")
    total, tiles = score_dataset(lines, refs, mpps, cfg=cfg, workers=args.workers, return_tiles=True)
    est = aggregate([tiles[t] for t in keep], cfg, [weights[t] for t in keep])
    with worker_pool(args.workers) as pool:
        nodes = {t: (n, px) for t, n, px in pool.map(_nodes, [(t, refs[t]) for t in keep], chunksize=32)}
    print(f"{len(keep)} test-like tiles; score {est['score']:.4f} = F1 {est['f1']:.4f} ({est['precision']:.3f}/{est['recall']:.3f}) "
          f"APLS {est['apls']:.4f} ({est['apls_tiles']}) TOPO {est['topo']:.4f} ({est['topo_p']:.3f}/{est['topo_r']:.3f})")
    w = np.array([weights[t] for t in keep])
    lab_px = np.array([tiles[t]["n_r"] for t in keep], float) * w
    holes = np.array([tiles[t]["t_ref"] for t in keep], float) * w
    marbles = np.array([tiles[t]["t_pred"] for t in keep], float) * w
    apls_w = np.array([0.0 if tiles[t]["apls"] is None else 1.0 for t in keep]) * w
    print("\nhow concentrated is each metric (share of its total weight held by the heaviest tiles)")
    print(f"{'heaviest tiles':>15s} {'line F1 (label px)':>19s} {'TOPO (holes)':>13s} {'APLS (tiles)':>13s}")
    for q in (0.01, 0.02, 0.05, 0.10, 0.20, 0.50):
        k = max(1, int(round(q * len(keep))))
        row = [np.sort(v)[::-1][:k].sum() / max(v.sum(), 1e-9) for v in (lab_px, holes, apls_w)]
        print(f"{100 * q:14.0f}% {100 * row[0]:18.1f}% {100 * row[1]:12.1f}% {100 * row[2]:12.1f}%")
    n_nodes = np.array([nodes[t][0] for t in keep])
    print("\ntiles by number of label nodes (junctions + line ends, as the scorer builds them)")
    print(f"{'label nodes':>12s} {'tiles':>6s} {'of tiles':>9s} {'of label px':>12s} {'of holes':>9s} | {'F1':>6s} {'P':>6s} {'R':>6s} | {'APLS':>6s} | "
          f"{'TOPO':>6s} {'P':>6s} {'R':>6s} | {'missed holes share':>18s}")
    fn_all = sum(weights[t] * (tiles[t]["t_ref"] - tiles[t]["t_hit"]) for t in keep)
    bins = [(0, 0), (1, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 10 ** 6)]
    for lo, hi in bins:
        sel = [t for t, n in zip(keep, n_nodes) if lo <= n <= hi]
        if not sel:
            continue
        a = aggregate([tiles[t] for t in sel], cfg, [weights[t] for t in sel])
        ws = sum(weights[t] for t in sel)
        fn = sum(weights[t] * (tiles[t]["t_ref"] - tiles[t]["t_hit"]) for t in sel)
        print(f"{(str(lo) if lo == hi else f'{lo}-{hi}' if hi < 10 ** 6 else f'{lo}+'):>12s} {len(sel):6d} {100 * ws / w.sum():8.1f}% "
              f"{100 * sum(weights[t] * tiles[t]['n_r'] for t in sel) / max(lab_px.sum(), 1e-9):11.1f}% "
              f"{100 * sum(weights[t] * tiles[t]['t_ref'] for t in sel) / max(holes.sum(), 1e-9):8.1f}% | {a['f1']:6.3f} {a['precision']:6.3f} {a['recall']:6.3f} | "
              f"{a['apls']:6.3f} | {a['topo']:6.3f} {a['topo_p']:6.3f} {a['topo_r']:6.3f} | {100 * fn / max(fn_all, 1e-9):17.1f}%")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({t: {**{k: (None if v is None else float(v)) for k, v in tiles[t].items()}, "w": float(weights[t]), "nodes": nodes[t][0],
                   "presence": presence[t], "mpp": mpps[t]} for t in keep}, open(str(out) + ".json", "w"))
    print(f"\nper-tile table: {out}.json")


if __name__ == "__main__":
    main()
