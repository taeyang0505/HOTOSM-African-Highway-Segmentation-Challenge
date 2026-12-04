"""Road-level label alignment: move every training label line onto the road the out-of-fold model sees next to it.

    python -I tools/align_roads.py --probs runs/oof_r1_ctxp/f*.npz --post configs/post_ctx_v4.yaml --data-dir DATA/zindi \
        --layout DATA/eda/layout.csv --out DATA/zindi/Train_aligned_roads.csv [--report DATA/eda/align_roads.json]

Why: the OSM lines sit about 1.2 m (RMS) beside the road, and the offset is the mapper's, road by road - parallel roads
of one tile are offset almost independently (correlation +0.23, docs/LB_CALIBRATION.md). tools/align_labels.py and
tools/align_field.py remove only what a whole tile has in common. Differently built models agree on the road position
to 0.3 m, so the model's line is a far better position than the label's; training on labels moved there gives the
2 m target band a road under it instead of a roof edge.

How, per tile, in the context window of its out-of-fold cache (the tile plus 64 px of its neighbours):
  1. predicted centrelines of the window (same post-processing, but short pieces kept and no tile gates);
  2. every label line of the window (the tile's and its neighbours') is sampled every 3 px; a sample votes for the
     move, along its own normal, to the nearest predicted line within --reach px that runs in the same direction;
  3. the votes are spread into a smooth 2-D displacement field (normalised Gaussian, --sigma px), so that samples
     close together - the two sides of a tile seam, the roads meeting at a junction - move alike, and a line with no
     prediction next to it stays where it is;
  4. the tile's own lines are moved by the field (ends on the tile border are prolonged first) and cut to the tile.
Only positions change: no line is added or removed. Validation and the leaderboard keep the original lines
(configs: data.train_labels). Each tile's prediction comes from a model that never saw that tile.

External tiles (tools/external_merge.py): --tile-only with the areas' probs_qa.npz and configs/post_v2.yaml, e.g.
    python -I tools/align_roads.py --tile-only --probs DATA/external/*/probs_qa.npz --post configs/post_v2.yaml \
        --data-dir DATA/external/_merged --layout DATA/external/_merged/layout.csv --out DATA/external/_merged/Train_roads.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import LineString, box

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.infer import load_probs  # noqa: E402
from hotroad.io import lines_to_wkt, parse_lines, read_rows  # noqa: E402
from hotroad.par import worker_pool  # noqa: E402
from hotroad.postprocess import PostCfg, _fill_missing_sides, prob_to_graph  # noqa: E402
from hotroad.testlike import read_layout  # noqa: E402

SIZE = 256


def densify(line: np.ndarray, step: float):
    """Points every `step` px along a polyline and the unit tangent at each."""
    p = np.asarray(line, dtype=np.float64)
    seg = np.hypot(*np.diff(p, axis=0).T)
    keep = np.r_[True, seg > 1e-9]
    p, seg = p[keep], seg[seg > 1e-9]
    if len(p) < 2:
        return np.zeros((0, 2)), np.zeros((0, 2))
    cum = np.r_[0.0, np.cumsum(seg)]
    s = np.unique(np.r_[np.arange(0.0, cum[-1], step), cum[-1]])
    pts = np.stack([np.interp(s, cum, p[:, 0]), np.interp(s, cum, p[:, 1])], axis=1)
    k = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg) - 1)
    tan = (p[k + 1] - p[k]) / seg[k][:, None]
    return pts, tan


def displacement_field(label_lines, pred_lines, shape, reach: float, sigma: float, max_angle: float = 35.0):
    """(H, W, 2) move in px for every window pixel, and the number of votes."""
    h, w = shape
    vx, vy, wt = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    q_pts, q_tan = [], []
    for ln in pred_lines:
        a, b = densify(ln, 1.0)
        q_pts.append(a)
        q_tan.append(b)
    if not q_pts or not sum(len(a) for a in q_pts):
        return np.zeros((h, w, 2), np.float32), 0
    q_pts, q_tan = np.vstack(q_pts), np.vstack(q_tan)
    tree = cKDTree(q_pts)
    cos_min = float(np.cos(np.deg2rad(max_angle)))
    votes = 0
    for ln in label_lines:
        pts, tan = densify(ln, 3.0)
        if not len(pts):
            continue
        dist, idx = tree.query(pts, k=6, distance_upper_bound=reach)
        for i in range(len(pts)):
            n = np.array([-tan[i, 1], tan[i, 0]])
            for d, j in zip(dist[i], idx[i]):
                if not np.isfinite(d):
                    break
                if abs(float(q_tan[j] @ tan[i])) < cos_min:
                    continue
                move = float((q_pts[j] - pts[i]) @ n) * n          # across the road only: never slide a line along itself
                x, y = int(round(pts[i, 0] - 0.5)), int(round(pts[i, 1] - 0.5))
                if 0 <= x < w and 0 <= y < h:
                    vx[y, x] += move[0]
                    vy[y, x] += move[1]
                    wt[y, x] += 1.0
                    votes += 1
                break
    if votes == 0:
        return np.zeros((h, w, 2), np.float32), 0
    blur = lambda a: cv2.GaussianBlur(a, (0, 0), sigma)             # noqa: E731
    lam = 0.3 / (2.0 * np.pi * sigma * sigma)                       # a lone vote far away fades instead of dragging lines along
    den = blur(wt) + lam
    return np.stack([blur(vx) / den, blur(vy) / den], axis=-1), votes


def move_lines(lines, field: np.ndarray, margin: int, step: float = 4.0, limit: float = 12.0):
    """The tile's lines moved by the field (window coordinates = tile coordinates + margin), cut to the tile."""
    frame = box(0.0, 0.0, float(SIZE), float(SIZE))
    out, moved = [], []
    for ln in lines:
        p = np.asarray(ln, dtype=np.float64)
        for end in (0, -1):                                           # prolong ends that sit on the tile border
            q = p[end]
            if min(q[0], q[1], SIZE - q[0], SIZE - q[1]) > 1e-6:
                continue
            v = q - p[1 if end == 0 else -2]
            norm = float(np.hypot(*v))
            if norm > 1e-9:
                extra = q + v / norm * (limit + 8.0)
                p = np.vstack([extra, p]) if end == 0 else np.vstack([p, extra])
        dense = [p[0]]
        for a, b in zip(p[:-1], p[1:]):
            k = max(1, int(np.ceil(np.hypot(*(b - a)) / step)))
            dense.extend(a + (b - a) * (i / k) for i in range(1, k + 1))
        dense = np.array(dense)
        xy = dense + margin - 0.5
        d = np.stack([ndimage.map_coordinates(field[..., c], [xy[:, 1], xy[:, 0]], order=1, mode="nearest") for c in (0, 1)], axis=1)
        mag = np.hypot(d[:, 0], d[:, 1])
        d *= np.minimum(1.0, limit / np.maximum(mag, 1e-9))[:, None]
        inside = (dense[:, 0] >= 0) & (dense[:, 0] <= SIZE) & (dense[:, 1] >= 0) & (dense[:, 1] <= SIZE)
        moved.extend(np.hypot(d[inside, 0], d[inside, 1]).tolist())
        geom = LineString(dense + d).simplify(0.25, preserve_topology=False).intersection(frame)
        for part in getattr(geom, "geoms", [geom]):
            if part.geom_type == "LineString" and part.length > 0:
                c = np.round(np.asarray(part.coords, dtype=np.float64), 2)
                c = c[np.r_[True, np.any(np.diff(c, axis=0) != 0, axis=1)]]
                if len(c) >= 2:
                    out.append(c)
    return out, moved


def near_share(lines, pred_tile_lines, tol: float) -> tuple:
    """(label px within tol of a predicted line, label px that have a predicted line within 12 px)."""
    if not lines or not pred_tile_lines:
        return 0, 0
    q = np.vstack([densify(ln, 1.0)[0] for ln in pred_tile_lines])
    if not len(q):
        return 0, 0
    tree = cKDTree(q)
    p = np.vstack([densify(ln, 1.0)[0] for ln in lines])
    d, _ = tree.query(p, k=1)
    return int((d <= tol).sum()), int((d <= 12.0).sum())


TILE_ONLY_MARGIN = 64


def stitch_tiles(ids, probs, layout, margin: int):
    """Windows with a margin for caches predicted tile by tile: every tile with the strips of its neighbours in the same
    cache around it, so that a road is moved alike on both sides of a tile seam. Returns (windows, present, margin)."""
    index = {}
    for i, t in enumerate(ids):
        if t in layout:
            index.setdefault(layout[t], i)
    n, ch = len(ids), probs.shape[1]
    side = SIZE + 2 * margin
    windows = np.zeros((n, ch, side, side), probs.dtype)
    present = np.zeros((n, 3, 3), bool)
    for i, t in enumerate(ids):
        windows[i, :, margin:margin + SIZE, margin:margin + SIZE] = probs[i]
        present[i, 1, 1] = True
        if t not in layout:
            continue
        comp, x0, y0 = layout[t]
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                j = index.get((comp, x0 + dx, y0 + dy))
                if not (dx or dy) or j is None:
                    continue
                dst_y = slice(0, margin) if dy < 0 else slice(margin, margin + SIZE) if dy == 0 else slice(margin + SIZE, side)
                dst_x = slice(0, margin) if dx < 0 else slice(margin, margin + SIZE) if dx == 0 else slice(margin + SIZE, side)
                src_y = slice(SIZE - margin, SIZE) if dy < 0 else slice(0, SIZE) if dy == 0 else slice(0, margin)
                src_x = slice(SIZE - margin, SIZE) if dx < 0 else slice(0, SIZE) if dx == 0 else slice(0, margin)
                windows[i, :, dst_y, dst_x] = probs[j][:, src_y, src_x]
                present[i, dy + 1, dx + 1] = True
    return windows, present, margin


def _job(args):
    tile, prob, mpp, cfg, margin, present, own, around, reach, sigma = args
    prob = _fill_missing_sides(prob.astype(np.float32) / 255.0, margin, present)
    graph = prob_to_graph(prob, mpp, cfg)
    if graph is None or not graph.edges or not own:
        return tile, None, None
    pred = graph.export(cfg.smooth_px * max(1, int(cfg.upscale)), cfg.simplify_px, cfg.ndigits, cfg.max_vertices)
    field, votes = displacement_field([ln + margin for ln in own] + around, pred, prob.shape[-2:], reach, sigma)
    if votes == 0:
        return tile, None, None
    new, moved = move_lines(own, field, margin)
    if not new:
        return tile, None, None
    pred_tile = [ln - margin for ln in pred]
    stats = {"moved_px": moved, "before": near_share(own, pred_tile, 4.0), "after": near_share(new, pred_tile, 4.0),
             "before2": near_share(own, pred_tile, 2.0)[0], "after2": near_share(new, pred_tile, 2.0)[0], "votes": votes}
    return tile, new, stats


def seam_gaps(labels, layout):
    """Distance from every road end on a shared tile border to the nearest end of the neighbour (px)."""
    cells = {}
    for t, p in layout.items():
        cells.setdefault(p, []).append(t)
    at = {p: ts[0] for p, ts in cells.items() if len(ts) == 1}

    def ends(lines, side):
        out = []
        for ln in lines:
            for p in (ln[0], ln[-1]):
                if side == "R" and abs(p[0] - SIZE) < 1e-6:
                    out.append(p[1])
                if side == "L" and abs(p[0]) < 1e-6:
                    out.append(p[1])
                if side == "B" and abs(p[1] - SIZE) < 1e-6:
                    out.append(p[0])
                if side == "T" and abs(p[1]) < 1e-6:
                    out.append(p[0])
        return np.array(out)
    gaps = []
    for (c, x, y), t in at.items():
        for dx, dy, sa, sb in ((1, 0, "R", "L"), (0, 1, "B", "T")):
            o = at.get((c, x + dx, y + dy))
            if o is None or t not in labels or o not in labels:
                continue
            a, b = ends(labels[t], sa), ends(labels[o], sb)
            if len(a) == 0 or len(b) == 0:
                gaps.extend([np.inf] * (len(a) + len(b)))
                continue
            d = np.abs(a[:, None] - b[None])
            gaps.extend(d.min(1))
            gaps.extend(d.min(0))
    return np.array(gaps)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True, help="out-of-fold context caches covering the training tiles")
    ap.add_argument("--post", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--csv", default="Train.csv")
    ap.add_argument("--layout", required=True)
    ap.add_argument("--reach", type=float, default=12.0, help="largest move searched, px (about 3.5 m)")
    ap.add_argument("--sigma", type=float, default=8.0, help="smoothness of the displacement field, px")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tile-only", action="store_true", help="accept caches without a margin (external tiles checked with "
                    "tools/external_qa.py): the tile predictions of one cache are stitched into windows first")
    ap.add_argument("--restitch", action="store_true", help="lay every tile's own prediction next to its neighbours' (from any "
                    "cache / fold) before aligning, so roads stay continuous across fold boundaries")
    ap.add_argument("--out", required=True)
    ap.add_argument("--also", nargs="*", default=[], help="other CSVs of --data-dir with the same tiles (Train_style.csv, "
                    "Train_weighted.csv): each is rewritten with the moved lines as <name>_roads.csv")
    ap.add_argument("--report")
    args = ap.parse_args()
    d = Path(args.data_dir)
    rows = read_rows(d / args.csv, ("ID",))
    labels = {r["ID"]: parse_lines(r.get("geometry")) for r in rows}
    layout = read_layout(args.layout)
    at = {}
    for t, p in layout.items():
        at.setdefault(p, t)
    # for the alignment the model's lines should include short and weak pieces, and no tile is switched off
    cfg = replace(PostCfg.from_dict(yaml.safe_load(Path(args.post).read_text())), min_len_m=8.0, gate_presence=0.0,
                  tile_min_len_m=0.0, city_shift_m={})
    done, mpp_of = [], {}
    sources = list(args.probs)
    if args.restitch:
        # out-of-fold caches hold only same-fold neighbours around each tile, so a road that crosses into a tile of another fold
        # was moved by two unrelated fields (44% of such road ends ended up more than 2 px apart). Here every tile's own
        # prediction (the centre of its window) is laid next to its neighbours' own predictions, whatever fold they are from.
        ids_all, centre, mpp_all = [], [], []
        for path in args.probs:
            c = load_probs(path)
            m0 = int(c["margin"])
            for i, t in enumerate(c["ids"]):
                ids_all.append(t)
                centre.append(c["probs"][i][:, m0:m0 + SIZE, m0:m0 + SIZE] if m0 else c["probs"][i])
                mpp_all.append(float(c["mpp"][i]))
            del c
        sources = [{"ids": ids_all, "probs": np.stack(centre), "mpp": np.array(mpp_all), "margin": 0, "present": None}]
        del centre
    with worker_pool(args.workers) as pool:
        for path in sources:                                 # one cache at a time: the windows of a large area take gigabytes
            c = load_probs(path) if isinstance(path, str) else path
            margin = int(c["margin"])
            if margin <= 0 and not (args.tile_only or args.restitch):
                raise SystemExit(f"{path}: a context cache (with a margin) is needed (or --tile-only)")
            windows, present_all = c["probs"], c["present"]
            if margin <= 0:
                windows, present_all, margin = stitch_tiles(c["ids"], c["probs"], layout, TILE_ONLY_MARGIN)
            jobs = []
            for i, t in enumerate(c["ids"]):
                if t not in labels or not labels[t]:
                    continue
                present = present_all[i] if present_all is not None else None
                around = []
                if t in layout:
                    comp, x0, y0 = layout[t]
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            other = at.get((comp, x0 + dx, y0 + dy))
                            if (dx or dy) and other is not None and other in labels and (present is None or present[dy + 1, dx + 1]):
                                shift = np.array([margin + dx * SIZE, margin + dy * SIZE], dtype=np.float64)
                                around.extend(np.asarray(ln, dtype=np.float64) + shift for ln in labels[other])
                jobs.append((t, windows[i], float(c["mpp"][i]), cfg, margin, present, labels[t], around, args.reach, args.sigma))
                mpp_of[t] = float(c["mpp"][i])
            done.extend(pool.map(_job, jobs, chunksize=16))
            del jobs, windows, c
    new = dict(labels)
    moved, before, after, cover, b2, a2, n_moved = [], 0, 0, 0, 0, 0, 0
    for t, lines, st in done:
        if lines is None:
            continue
        new[t] = lines
        n_moved += 1
        moved.extend((np.asarray(st["moved_px"]) * mpp_of[t]).tolist())
        before += st["before"][0]
        after += st["after"][0]
        cover += st["before"][1]
        b2 += st["before2"]
        a2 += st["after2"]
    fields = list(rows[0].keys())                        # every column of the input is kept (weight, area ...), only geometry changes
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            t = r["ID"]
            w.writerow({**r, "geometry": lines_to_wkt(new[t], 2, "corner") if new[t] else r.get("geometry", "")})
    for name in args.also:                               # subsets / weighted copies of the same tiles
        sub = read_rows(d / name, ("ID",))
        with open(d / (Path(name).stem + "_roads.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(sub[0].keys()))
            w.writeheader()
            for r in sub:
                t = r["ID"]
                w.writerow({**r, "geometry": lines_to_wkt(new[t], 2, "corner") if new.get(t) else r.get("geometry", "")})
    moved = np.array(moved)
    n_road = sum(1 for t in labels if labels[t])
    print(f"{len(rows)} tiles, {n_road} with roads, {n_moved} moved ({100 * n_moved / max(n_road, 1):.0f}%)")
    print(f"move per label point (m): median {np.median(moved):.2f}, 75% {np.percentile(moved, 75):.2f}, 90% {np.percentile(moved, 90):.2f}, "
          f"99% {np.percentile(moved, 99):.2f}; share moved more than 1 m: {100 * (moved > 1.0).mean():.0f}%")
    print(f"label length that has a predicted road within 12 px: within 4 px of it {100 * before / max(cover, 1):.1f}% -> {100 * after / max(cover, 1):.1f}%, "
          f"within 2 px {100 * b2 / max(cover, 1):.1f}% -> {100 * a2 / max(cover, 1):.1f}%")
    for name, lab in (("original", labels), ("road-aligned", new)):
        g = seam_gaps(lab, layout)
        fin = g[np.isfinite(g)]
        print(f"seams, {name:12s}: {len(g)} road ends on shared borders, median gap to the partner {np.median(fin):.2f} px, "
              f"90% {np.percentile(fin, 90):.2f} px, more than 2 px {100 * np.mean(g > 2):.1f}%")
    if args.report:
        Path(args.report).write_text(json.dumps({"tiles_moved": n_moved, "median_m": float(np.median(moved)),
                                                 "p90_m": float(np.percentile(moved, 90))}))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
