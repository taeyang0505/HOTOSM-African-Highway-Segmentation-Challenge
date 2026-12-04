"""How the scorer sees one tile: APLS control points and TOPO seeds / holes / marbles drawn on the image.

    python tools/show_scoring.py --out docs/figures/scoring_view.png [--tiles ID ID ID]

Column 1: image, label (yellow) and prediction (cyan).
Column 2 (APLS): control points of the LABEL graph (nodes and a point every ~10 m). For each point the scorer takes the
  shortest path along the label to every other point and compares its length with the path between the same places on
  our graph. Dot colour = share of that point's paths we reproduce (green all, red none); a cross = no predicted road within 4 m.
Column 3 (TOPO): rings = label nodes used as start points (white: a predicted node lies within reach, red: none -> all of
  its holes are lost); small dots = holes placed every 10 m along the label around the start points (green: matched by a
  marble walked along our graph, magenta: not matched); orange = our marbles that match no hole.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from scipy.sparse.csgraph import dijkstra

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad import scorer_raster as sr  # noqa: E402
from hotroad.infer import load_probs  # noqa: E402
from hotroad.io import imread_rgb, parse_lines, read_rows  # noqa: E402
from hotroad.postprocess import PostCfg, prob_to_lines  # noqa: E402

FIX = 0.25                                      # the leaderboard behaves as if every tile were 0.25 m per pixel (line F1, TOPO)


def apls_points(checked, other, snap_m=4.0, spacing=10.0, min_path=10.0):
    """Control points of `checked` (metres), whether each snaps to `other`, and the share of its paths kept."""
    inserts = [(e, arc) for e in range(len(checked.edges)) for arc in sr.midpoints(float(checked.lengths[e]), spacing)]
    count = checked.n + len(inserts)
    if count < 2:
        return np.zeros((0, 2)), np.zeros(0, bool), np.zeros(0)
    mat, mid_ids = sr._augment(checked, inserts)
    ids = np.r_[np.arange(checked.n), mid_ids].astype(np.int64)
    d_c = np.atleast_2d(dijkstra(mat, directed=False, indices=ids))[:, ids]
    xy = np.vstack([checked.xy] + [sr._point_at(checked.edges[e][2], arc)[None] for e, arc in inserts])
    snapped = np.zeros(count, dtype=bool)
    d_o = np.full((count, count), np.inf)
    if other.edges:
        edge, arc, dist = sr._snap(other, xy)
        snapped = dist <= snap_m
        if snapped.any():
            where = np.nonzero(snapped)[0]
            mat_o, ins = sr._augment(other, [(edge[i], arc[i]) for i in where])
            d_o[np.ix_(where, where)] = np.atleast_2d(dijkstra(mat_o, directed=False, indices=ins))[:, ins]
    off = ~np.eye(count, dtype=bool)
    connected = np.isfinite(d_c) & off
    start_lost = connected & ~snapped[:, None]
    rest = connected & snapped[:, None] & (d_c >= min_path)
    lost = rest & (~snapped[None, :] | ~np.isfinite(d_o))
    ok = rest & ~lost
    with np.errstate(invalid="ignore", divide="ignore"):
        pen = np.where(ok, np.minimum(1.0, np.abs(d_c - d_o) / d_c), 0.0)
    total = start_lost.sum(1) + rest.sum(1)
    penalty = start_lost.sum(1) + lost.sum(1) + pen.sum(1)
    kept = np.where(total > 0, 1.0 - penalty / np.maximum(total, 1), np.nan)
    return xy, snapped, kept


def topo_view(ref, pred, radius=60.0, interval=10.0, hole=4.0):
    seeds, holes_ok, holes_bad, marbles_bad = [], [], [], []
    for seed in range(ref.n):
        holes = sr.points_around(ref, seed, radius, interval)
        if pred.n == 0:
            seeds.append((ref.xy[seed], False)); holes_bad += list(holes); continue
        dist = np.hypot(pred.xy[:, 0] - ref.xy[seed, 0], pred.xy[:, 1] - ref.xy[seed, 1])
        origin = int(dist.argmin())
        if dist[origin] > hole:
            seeds.append((ref.xy[seed], False)); holes_bad += list(holes); continue
        seeds.append((ref.xy[seed], True))
        marbles = sr.points_around(pred, origin, radius, interval)
        free = np.ones(len(holes), dtype=bool)
        for m in marbles:
            dd = np.hypot(holes[:, 0] - m[0], holes[:, 1] - m[1]); dd[~free] = np.inf
            k = int(dd.argmin()) if len(dd) else -1
            if k >= 0 and dd[k] <= hole:
                free[k] = False
            else:
                marbles_bad.append(m)
        holes_ok += list(holes[~free]); holes_bad += list(holes[free])
    return seeds, np.array(holes_ok).reshape(-1, 2), np.array(holes_bad).reshape(-1, 2), np.array(marbles_bad).reshape(-1, 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / "대회_data/HOTOSM"))
    ap.add_argument("--out", default="docs/figures/scoring_view.png")
    ap.add_argument("--tiles", nargs="*", default=[])
    args = ap.parse_args()
    D = Path(args.data)
    rows = {r["ID"]: r for r in read_rows(D / "zindi/Train.csv", ("ID",))}
    saved = json.load(open(D / "eda/oof/tiles_ctx_lb2.json"))
    T, inside = saved["profiles"]["lb"], saved["interior"]
    picks = list(args.tiles)
    if not picks:
        def first(cond):
            c = sorted(((r["n_r"], t) for t, r in T.items() if inside.get(t) and r.get("n_p") and r.get("n_r", 0) >= 380 and r.get("apls") is not None and cond(r)), reverse=True)
            return c[0][1] if c else None
        p = lambda r: r["hit_p"] / r["n_p"]
        q = lambda r: r["hit_r"] / r["n_r"]
        topo = lambda r: 2 * r["t_hit"] / max(r["t_pred"] + r["t_ref"], 1)
        picks = [first(lambda r: p(r) > 0.7 and q(r) > 0.7 and r["apls"] < 0.5),
                 first(lambda r: 0.55 < p(r) < 0.7 and 0.5 < q(r) < 0.66 and 0.5 < r["apls"] < 0.75),
                 first(lambda r: p(r) > 0.75 and q(r) > 0.75 and topo(r) < 0.45)]
        picks = [t for t in picks if t]
    where = {}
    for k in range(5):
        cache = load_probs(D / f"runs/oof_r1_ctxp/f{k}.npz")
        for i, t in enumerate(cache["ids"]):
            where[t] = (cache, i)
    post = PostCfg.from_dict(yaml.safe_load(open(Path(__file__).resolve().parents[1] / "configs/post_ctx_v4.yaml")))
    S = 4
    fig, axes = plt.subplots(len(picks), 3, figsize=(15.6, 5.3 * len(picks)), dpi=140, squeeze=False)
    cmap = plt.get_cmap("RdYlGn")
    for r, t in enumerate(picks):
        cache, i = where[t]
        prob = cache["probs"][i].astype(np.float32) / 255.0
        mpp = float(rows[t]["metres_per_pixel"])
        label = parse_lines(rows[t].get("geometry"))
        pred = prob_to_lines(prob, mpp, post, presence=float(cache["presence"][i]), margin=int(cache["margin"]))
        base = cv2.resize(imread_rgb(D / f"zindi/images/{t}.png"), (256 * S, 256 * S), interpolation=cv2.INTER_CUBIC)
        both = base.copy()
        for lines, col in ((pred, (0, 229, 255)), (label, (255, 214, 0))):
            for ln in lines:
                cv2.polylines(both, [np.round(np.asarray(ln) * S * 4).astype(np.int32).reshape(-1, 1, 2)], False, col, 2, cv2.LINE_AA, 2)
        dim = (both.astype(np.float32) * 0.55).astype(np.uint8)
        lm, pm = sr.draw_mask(label, 256, 256), sr.draw_mask(pred, 256, 256)
        g = lambda m, mp: sr.mask_to_graph(sr.drop_small_fragments(m, mp, 5.0), mp)
        xy, snapped, kept = apls_points(g(lm, mpp), g(pm, mpp))
        a_ref, a_pred = sr.apls_side(g(lm, mpp), g(pm, mpp), 4.0, 10.0, 10.0), sr.apls_side(g(pm, mpp), g(lm, mpp), 4.0, 10.0, 10.0)
        seeds, h_ok, h_bad, m_bad = topo_view(g(lm, FIX), g(pm, FIX))
        axes[r, 0].imshow(both); axes[r, 0].set_title(f"{t}: label (yellow) and prediction (cyan)", fontsize=10)
        ax = axes[r, 1]; ax.imshow(dim)
        px = (xy / mpp + 0.5) * S
        for k in range(len(px)):
            if not snapped[k]:
                ax.plot(px[k, 0], px[k, 1], "x", color="#ff3030", ms=9, mew=2.5)
            elif not np.isnan(kept[k]):
                ax.plot(px[k, 0], px[k, 1], "o", color=cmap(float(kept[k])), ms=8, mec="white", mew=0.8)
        fmt = lambda v: "–" if v is None else f"{v:.2f}"
        ax.set_title(f"APLS view: label paths we keep {fmt(a_ref)}, our paths the label has {fmt(a_pred)}", fontsize=10)
        ax = axes[r, 2]; ax.imshow(dim)
        for arr, col, ms in ((h_ok, "#39d353", 6), (h_bad, "#ff3bd0", 6), (m_bad, "#ffa726", 5)):
            if len(arr):
                ax.plot((arr[:, 0] / FIX + 0.5) * S, (arr[:, 1] / FIX + 0.5) * S, "o", color=col, ms=ms, mec="black", mew=0.4, ls="none")
        for xy0, alive in seeds:
            ax.plot((xy0[0] / FIX + 0.5) * S, (xy0[1] / FIX + 0.5) * S, "o", mfc="none", mec="white" if alive else "#ff3030", ms=15, mew=2.4)
        tp, n_bad, n_m = len(h_ok), len(h_bad), len(m_bad)
        ax.set_title(f"TOPO view: holes matched {tp}, missed {n_bad}, extra marbles {n_m};  start points alive {sum(a for _, a in seeds)}/{len(seeds)}", fontsize=10)
        for a in axes[r]:
            a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, facecolor="white")
    print("wrote", args.out, picks)


if __name__ == "__main__":
    main()
