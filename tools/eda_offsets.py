"""Per-tile displacement between the reference centrelines and the model's predictions.

    python -I tools/eda_offsets.py --probs oof/f*.npz --post POST.yaml --data-dir DATA/zindi \
        --layout DATA/eda/layout.csv --folds DATA/zindi/folds_spatial.csv --out DATA/eda/oof/offsets.json

For every tile the rigid shift o (metres) with "reference ~ prediction + o" is fitted by a few
point-to-line ICP steps (only the component across the road is observable on a straight road, so
the fit is regularised towards zero along the road). The script then reports
  - how large the shifts are,
  - whether neighbouring tiles share them (spatial correlation by tile distance),
  - the score if the prediction were moved by the fitted shift (an upper bound: it uses the labels),
  - the score if it were moved by the average shift of the neighbouring tiles only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.infer import load_probs  # noqa: E402
from hotroad.io import parse_lines, read_rows, to_float  # noqa: E402
from hotroad.metrics import ScoreCfg, aggregate, score_dataset  # noqa: E402
from hotroad.par import worker_pool  # noqa: E402
from hotroad.postprocess import PostCfg, probs_to_lines  # noqa: E402
from hotroad.testlike import city_weights, interior_tiles, read_folds, read_layout  # noqa: E402


def sample(lines, step: float):
    """Points every `step` along the lines with unit tangents: (N, 2), (N, 2)."""
    pts, tan = [], []
    for ln in lines:
        p = np.asarray(ln, dtype=np.float64)
        if len(p) < 2:
            continue
        seg = np.diff(p, axis=0)
        length = np.hypot(seg[:, 0], seg[:, 1])
        for a, v, L in zip(p[:-1], seg, length):
            if L <= 1e-9:
                continue
            n = max(1, int(np.ceil(L / step)))
            t = (np.arange(n) + 0.5) / n
            pts.append(a[None] + t[:, None] * v[None])
            tan.append(np.repeat((v / L)[None], n, axis=0))
    if not pts:
        return np.zeros((0, 2)), np.zeros((0, 2))
    return np.vstack(pts), np.vstack(tan)


def fit_shift(pred, ref, mpp: float, reach_m: float = 6.0, step_m: float = 0.5, rounds: int = 4, ridge: float = 0.02):
    """Shift o (metres) with ref ~ pred + o, plus diagnostics. None when it cannot be fitted."""
    p_xy, p_t = sample(pred, step_m / mpp)
    r_xy, r_t = sample(ref, step_m / mpp)
    if len(p_xy) < 8 or len(r_xy) < 8:
        return None
    p_xy, r_xy = p_xy * mpp, r_xy * mpp
    tree = cKDTree(p_xy)
    o = np.zeros(2)
    used = 0
    normal = np.zeros((2, 2))
    for _ in range(rounds):
        dist, idx = tree.query(r_xy - o, distance_upper_bound=reach_m)
        ok = np.isfinite(dist)
        if ok.sum() < 8:
            return None
        j = idx[ok]
        parallel = np.abs((r_t[ok] * p_t[j]).sum(1)) > 0.85
        if parallel.sum() < 8:
            return None
        q, tq = p_xy[j][parallel], p_t[j][parallel]
        n = np.column_stack([-tq[:, 1], tq[:, 0]])
        resid = ((r_xy[ok][parallel] - q) * n).sum(1)          # signed distance across the predicted road
        w = 1.0 / (1.0 + (np.abs(resid - (o * n).sum(1)) / 2.0) ** 2)      # down-weight roads that simply differ
        normal = (n * w[:, None]).T @ n
        rhs = (n * w[:, None]).T @ resid
        o = np.linalg.solve(normal + ridge * w.sum() * np.eye(2), rhs)
        used = int(parallel.sum())
    eig = np.linalg.eigvalsh(normal / max(normal.trace(), 1e-9))
    return {"o": [float(o[0]), float(o[1])], "n": used, "aniso": float(eig[0])}   # aniso ~0: one road direction only


def _fit_job(args):
    t, pred, ref, mpp = args
    return t, fit_shift(pred, ref, mpp)


def shifted(lines, o, mpp: float, size: int = 256):
    """Move lines by o metres and clip them to the tile."""
    from shapely.geometry import LineString, box
    out = []
    frame = box(0, 0, size, size)
    for ln in lines:
        g = LineString(np.asarray(ln, dtype=np.float64) + np.asarray(o) / mpp).intersection(frame)
        for part in getattr(g, "geoms", [g]):
            if part.geom_type == "LineString" and part.length > 0:
                out.append(np.asarray(part.coords))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--profile", nargs="+", default=["vector", "raster"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out")
    args = ap.parse_args()

    d = Path(args.data_dir)
    labels = {r["ID"]: parse_lines(r.get("geometry")) for r in read_rows(d / "Train.csv", ("ID",))}
    test_mpp = [to_float(r.get("metres_per_pixel"), 0.2953) for r in read_rows(d / "Test.csv", ("ID",))]
    probs, mpps, presence = {}, {}, {}
    for path in args.probs:
        cache = load_probs(path)
        for k, tile in enumerate(cache["ids"]):
            probs[tile], mpps[tile], presence[tile] = cache["probs"][k], float(cache["mpp"][k]), float(cache["presence"][k])
    post = PostCfg.from_dict(yaml.safe_load(Path(args.post).read_text()))
    lines = probs_to_lines(probs, mpps, post, workers=args.workers, presence=presence)
    refs = {t: labels[t] for t in probs}
    layout = read_layout(args.layout)
    fold, _ = read_folds(args.folds)
    inside = interior_tiles(probs, layout, fold)

    jobs = [(t, lines[t], refs[t], mpps[t]) for t in probs if lines[t] and refs[t]]
    with worker_pool(args.workers) as pool:
        fits = {t: f for t, f in pool.map(_fit_job, jobs, chunksize=32) if f is not None}
    o = {t: np.array(f["o"]) for t, f in fits.items()}
    firm = [t for t, f in fits.items() if f["aniso"] > 0.08 and f["n"] >= 60]      # both components observable
    print(f"{len(probs)} tiles, shift fitted on {len(fits)}, both components well determined on {len(firm)}")
    mag = np.array([np.hypot(*o[t]) for t in fits])
    print("all fitted tiles : |o| quantiles (m) " + " ".join(f"{q:.0%}:{np.quantile(mag, q):.2f}" for q in (0.25, 0.5, 0.75, 0.9, 0.95)))
    arr = np.array([o[t] for t in firm])
    print(f"well determined  : mean ({arr[:, 0].mean():+.2f}, {arr[:, 1].mean():+.2f}) m, sd ({arr[:, 0].std():.2f}, {arr[:, 1].std():.2f}) m, "
          f"|o| > 1 m on {100 * (np.hypot(arr[:, 0], arr[:, 1]) > 1).mean():.0f}%, > 2 m on {100 * (np.hypot(arr[:, 0], arr[:, 1]) > 2).mean():.0f}%")

    # --- do neighbours share the shift? -------------------------------------------------
    at = {layout[t]: t for t in firm if t in layout}
    print("\nspatial correlation of the fitted shift between tiles `lag` tiles apart (well-determined tiles only)")
    print("| lag (tiles) | pairs | corr x | corr y | mean |difference| (m) |\n|---|---|---|---|---|")
    for lag in (1, 2, 3, 5, 8, 12, 20, 40):
        a, b = [], []
        for (c, x, y), t in at.items():
            for dx, dy in ((lag, 0), (0, lag)):
                u = at.get((c, x + dx, y + dy))
                if u is not None:
                    a.append(o[t])
                    b.append(o[u])
        if len(a) < 30:
            continue
        a, b = np.array(a), np.array(b)
        print(f"| {lag} | {len(a)} | {np.corrcoef(a[:, 0], b[:, 0])[0, 1]:.2f} | {np.corrcoef(a[:, 1], b[:, 1])[0, 1]:.2f} | "
              f"{np.hypot(*(a - b).T).mean():.2f} |")
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(firm))
    a, b = arr, arr[perm]
    print(f"| random pairs | {len(a)} | {np.corrcoef(a[:, 0], b[:, 0])[0, 1]:.2f} | {np.corrcoef(a[:, 1], b[:, 1])[0, 1]:.2f} | {np.hypot(*(a - b).T).mean():.2f} |")

    # --- neighbourhood mean (leave the tile itself out) -----------------------------------
    pos = {t: layout[t] for t in fits if t in layout}
    by_comp = {}
    for t, (c, x, y) in pos.items():
        by_comp.setdefault(c, []).append(t)
    local = {}
    for radius in (2, 4):
        loc = {}
        for c, members in by_comp.items():
            xy = np.array([pos[t][1:] for t in members], dtype=float)
            wgt = np.array([min(fits[t]["n"], 400) * min(1.0, fits[t]["aniso"] / 0.08) for t in members])
            vec = np.array([o[t] for t in members])
            tree = cKDTree(xy)
            for k, t in enumerate(members):
                near = [j for j in tree.query_ball_point(xy[k], radius + 0.01, p=np.inf) if j != k]
                if len(near) >= 3 and wgt[near].sum() > 0:
                    loc[t] = (vec[near] * wgt[near, None]).sum(0) / wgt[near].sum()
        local[radius] = loc
        both = [t for t in firm if t in loc]
        la, oa = np.array([loc[t] for t in both]), np.array([o[t] for t in both])
        print(f"\nneighbourhood mean (Chebyshev radius {radius} tiles, tile itself excluded): {len(loc)} tiles; on well-determined tiles "
              f"corr x {np.corrcoef(la[:, 0], oa[:, 0])[0, 1]:.2f}, corr y {np.corrcoef(la[:, 1], oa[:, 1])[0, 1]:.2f}; "
              f"residual sd ({(oa - la)[:, 0].std():.2f}, {(oa - la)[:, 1].std():.2f}) m vs raw ({oa[:, 0].std():.2f}, {oa[:, 1].std():.2f})")

    # --- what would moving the prediction be worth? ---------------------------------------
    keep = [t for t in probs if inside[t]]
    weights, _ = city_weights({t: mpps[t] for t in keep}, test_mpp)
    w = [weights[t] for t in keep]
    variants = {"as predicted": {t: lines[t] for t in keep},
                "moved by the tile's own fitted shift (uses labels)": {t: shifted(lines[t], o[t], mpps[t]) if t in o else lines[t] for t in keep}}
    for radius, loc in local.items():
        variants[f"moved by the neighbours' mean shift, radius {radius} (uses neighbours' labels)"] = {
            t: shifted(lines[t], loc[t], mpps[t]) if t in loc else lines[t] for t in keep}
    ref_keep = {t: refs[t] for t in keep}
    for profile in args.profile:
        cfg = ScoreCfg(profile=profile)
        print(f"\n### scorer profile: {profile}\n")
        for name, pred in variants.items():
            _, tiles = score_dataset(pred, ref_keep, mpps, cfg=cfg, workers=args.workers, return_tiles=True)
            s = aggregate([tiles[t] for t in keep], cfg, w)
            print(f"{s['score']:.4f} (F1 {s['f1']:.3f} P{s['precision']:.3f}/R{s['recall']:.3f}, APLS {s['apls']:.3f}, TOPO {s['topo']:.3f})  {name}")
    if args.out:
        Path(args.out).write_text(json.dumps({t: {**f, "pos": list(layout[t]) if t in layout else None, "fold": fold.get(t)} for t, f in fits.items()}))
        print(f"\nfitted shifts -> {args.out}")


if __name__ == "__main__":
    main()
