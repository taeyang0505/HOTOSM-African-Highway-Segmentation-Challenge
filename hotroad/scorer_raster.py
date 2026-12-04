"""Raster scorer: an independent reimplementation of the organiser-side "scorer A".

The algorithm follows the public description of AbdelrahmanKatkat/hs-hot (commit
b219ba3cd4) - see docs/SCORER_NOTES.md. No code was copied; the repo has no licence.
Lines are drawn as 1-px rasters, turned into a pixel graph, and scored with
buffered line F1 (1 m), APLS and TOPO. Lengths are metres = pixels * metres_per_pixel.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

_NB = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))          # visiting order
_RING = ((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))        # clockwise from NW
_EIGHT = np.ones((3, 3), dtype=bool)


# ----------------------------------------------------------------------------
# rasterisation and line F1
# ----------------------------------------------------------------------------
def draw_mask(lines: Sequence[np.ndarray], h: int, w: int) -> np.ndarray:
    """1-px rasterisation with Pillow, as the scorer does (coordinates are truncated to pixels)."""
    img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(img)
    for ln in lines:
        pts = [(float(x), float(y)) for x, y in np.asarray(ln, dtype=np.float64)[:, :2]]
        if len(pts) >= 2:
            draw.line(pts, fill=1, width=1)
    return np.asarray(img) > 0


def line_counts(pred: np.ndarray, ref: np.ndarray, mpp: float, tol_m: float = 1.0, tol_px: float = 0.0) -> Tuple[int, int, int, int]:
    """(pred px within tol of ref, pred px, ref px within tol of pred, ref px).

    tol_px > 0 replaces the metric tolerance by a fixed pixel distance (leaderboard calibration,
    docs/LB_CALIBRATION.md: the live line F1 behaves like a 4-pixel tolerance, not 1 m = 3.39 px)."""
    n_p, n_r = int(pred.sum()), int(ref.sum())
    hit_p = hit_r = 0
    if n_p and n_r:
        d_ref, d_pred = ndimage.distance_transform_edt(~ref)[pred], ndimage.distance_transform_edt(~pred)[ref]
        if tol_px > 0:
            hit_p, hit_r = int((d_ref <= tol_px + 1e-9).sum()), int((d_pred <= tol_px + 1e-9).sum())
        else:
            hit_p, hit_r = int((d_ref * mpp <= tol_m).sum()), int((d_pred * mpp <= tol_m).sum())
    return hit_p, n_p, hit_r, n_r


# ----------------------------------------------------------------------------
# raster -> graph
# ----------------------------------------------------------------------------
class PixGraph:
    def __init__(self, xy, edges, node_pix):
        self.xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)        # node coordinates, metres
        self.edges: List[Tuple[int, int, np.ndarray]] = edges           # (u, v, polyline in metres)
        self.node_pix = node_pix                                        # one (row, col) per node
        self.lengths = np.array([_poly_len(p) for _, _, p in edges], dtype=np.float64)

    @property
    def n(self) -> int:
        return len(self.xy)


def _poly_len(p: np.ndarray) -> float:
    d = np.diff(p, axis=0)
    return float(np.hypot(d[:, 0], d[:, 1]).sum())


def mask_to_graph(mask: np.ndarray, mpp: float) -> PixGraph:
    h, w = mask.shape
    if not mask.any():
        return PixGraph(np.zeros((0, 2)), [], [])
    pad = np.zeros((h + 2, w + 2), dtype=bool)
    pad[1:-1, 1:-1] = mask
    ring = [pad[1 + dr:h + 1 + dr, 1 + dc:w + 1 + dc] for dr, dc in _RING]
    cross = np.zeros((h, w), dtype=np.int32)
    for k in range(8):
        cross += (~ring[k]) & ring[(k + 1) % 8]
    junction = mask & (cross >= 3)
    end = mask & (cross <= 1)

    node_id = -np.ones((h + 2, w + 2), dtype=np.int64)                   # padded indexing
    coords: List[Tuple[float, float]] = []
    node_pix: List[Tuple[int, int]] = []
    lab, count = ndimage.label(junction, structure=_EIGHT)
    for k in range(1, count + 1):
        rr, cc = np.nonzero(lab == k)
        node_id[rr + 1, cc + 1] = len(coords)
        coords.append((float(cc.mean()) * mpp, float(rr.mean()) * mpp))
        node_pix.append((int(rr[0]), int(cc[0])))
    for r, c in zip(*np.nonzero(end)):
        node_id[r + 1, c + 1] = len(coords)
        coords.append((float(c) * mpp, float(r) * mpp))
        node_pix.append((int(r), int(c)))

    visited = np.zeros((h + 2, w + 2), dtype=bool)
    edges: List[Tuple[int, int, np.ndarray]] = []
    direct = set()

    def neighbours(p):
        r, c = p
        return [(r + dr, c + dc) for dr, dc in _NB if pad[r + dr, c + dc]]

    def new_node(p) -> int:
        node_id[p] = len(coords)
        coords.append(((p[1] - 1) * mpp, (p[0] - 1) * mpp))
        node_pix.append((p[0] - 1, p[1] - 1))
        return len(coords) - 1

    def trace(p, q, u):
        chain = [q]
        visited[q] = True
        prev, cur = p, q
        while True:
            ends, forward = [], []
            for nb in neighbours(cur):
                if nb == prev:
                    continue
                nid = node_id[nb]
                if nid >= 0:
                    if nid != u or len(chain) >= 3:
                        ends.append(nb)
                elif not visited[nb]:
                    forward.append(nb)
            if ends:
                stop = min(ends, key=lambda nb: (nb[0] - cur[0]) ** 2 + (nb[1] - cur[1]) ** 2)
                return chain, int(node_id[stop])
            if not forward:
                return chain, new_node(cur)
            nxt = max(forward, key=lambda nb: (nb[0] - prev[0]) ** 2 + (nb[1] - prev[1]) ** 2)
            for nb in forward:
                if nb != nxt and abs(nb[0] - nxt[0]) <= 1 and abs(nb[1] - nxt[1]) <= 1:
                    visited[nb] = True
            visited[nxt] = True
            chain.append(nxt)
            prev, cur = cur, nxt

    def walk_from(p):
        u = int(node_id[p])
        for q in neighbours(p):
            v = int(node_id[q])
            if v >= 0:
                if v != u and (min(u, v), max(u, v)) not in direct:
                    direct.add((min(u, v), max(u, v)))
                    edges.append((u, v, np.array([coords[u], coords[v]])))
            elif not visited[q]:
                chain, stop = trace(p, q, u)
                poly = [coords[u]] + [((c - 1) * mpp, (r - 1) * mpp) for r, c in chain] + [coords[stop]]
                edges.append((u, stop, np.array(poly)))

    rows, cols = np.nonzero(junction | end)                              # row-major order
    for r, c in zip(rows, cols):
        walk_from((int(r) + 1, int(c) + 1))

    # leftovers: closed rings that touch nothing already traced
    left = pad & (node_id < 0) & ~visited
    if left.any():
        touched = ndimage.binary_dilation((node_id >= 0) | visited, structure=_EIGHT)
        lab2, count2 = ndimage.label(left, structure=_EIGHT)
        for k in range(1, count2 + 1):
            piece = lab2 == k
            if (piece & touched).any():
                continue
            rr, cc = np.nonzero(piece)
            start = (int(rr[0]), int(cc[0]))
            new_node(start)
            walk_from(start)
    return PixGraph(coords, edges, node_pix)


def _node_matrix(g: PixGraph):
    """Sparse adjacency between nodes (shortest parallel edge, loops ignored)."""
    best = {}
    for (u, v, _), length in zip(g.edges, g.lengths):
        if u != v:
            key = (min(u, v), max(u, v))
            best[key] = min(best.get(key, np.inf), max(length, 1e-9))
    if not best:
        return coo_matrix((g.n, g.n)).tocsr()
    keys = np.array(list(best.keys()))
    vals = np.array(list(best.values()))
    return coo_matrix((np.r_[vals, vals], (np.r_[keys[:, 0], keys[:, 1]], np.r_[keys[:, 1], keys[:, 0]])),
                      shape=(g.n, g.n)).tocsr()


def drop_small_fragments(mask: np.ndarray, mpp: float, min_len_m: float = 5.0) -> np.ndarray:
    """Erase 8-connected pixel pieces whose every graph component is shorter than min_len_m.

    A component's length is max(graph diameter, longest single edge)."""
    if not mask.any():
        return mask
    g = mask_to_graph(mask, mpp)
    if g.n == 0:
        return mask
    adj = _node_matrix(g)
    count, comp = connected_components(adj, directed=False)
    longest_edge = np.zeros(count)
    for (u, _, _), length in zip(g.edges, g.lengths):
        longest_edge[comp[u]] = max(longest_edge[comp[u]], length)
    pieces, n_pieces = ndimage.label(mask, structure=_EIGHT)
    piece_short = np.ones(n_pieces + 1, dtype=bool)
    for k in range(count):
        nodes = np.nonzero(comp == k)[0]
        if len(nodes) > 100:
            length = np.inf
        else:
            d = dijkstra(adj, directed=False, indices=nodes)[:, nodes]
            d = d[np.isfinite(d)]
            length = max(float(d.max()) if len(d) else 0.0, float(longest_edge[k]))
        r, c = g.node_pix[int(nodes[0])]
        if length >= min_len_m:
            piece_short[pieces[r, c]] = False
    piece_short[0] = False
    return mask & ~piece_short[pieces]


# ----------------------------------------------------------------------------
# APLS
# ----------------------------------------------------------------------------
def midpoints(length: float, spacing: float) -> List[float]:
    if length <= 0 or length < 0.75 * spacing:
        return []
    if length <= spacing:
        return [length / 2.0]
    parts = len(np.arange(0.0, length, spacing))
    return [k * length / parts for k in range(1, parts)]


def _point_at(poly: np.ndarray, arc: float) -> np.ndarray:
    seg = np.hypot(*np.diff(poly, axis=0).T)
    cum = np.r_[0.0, np.cumsum(seg)]
    i = int(np.clip(np.searchsorted(cum, arc, side="right") - 1, 0, len(seg) - 1))
    t = (arc - cum[i]) / seg[i] if seg[i] > 0 else 0.0
    return poly[i] + t * (poly[i + 1] - poly[i])


def _augment(g: PixGraph, inserts: Sequence[Tuple[int, float]]):
    """Split edges at (edge, arc) positions. Returns (csr matrix, node id of every insert)."""
    by_edge = {}
    for k, (e, arc) in enumerate(inserts):
        by_edge.setdefault(int(e), []).append((float(arc), k))
    ids = np.empty(len(inserts), dtype=np.int64)
    best = {}
    nxt = g.n
    for e, (u, v, _) in enumerate(g.edges):
        stops = [(0.0, u)]
        for arc, k in sorted(by_edge.get(e, [])):
            ids[k] = nxt
            stops.append((arc, nxt))
            nxt += 1
        stops.append((float(g.lengths[e]), v))
        for (a0, n0), (a1, n1) in zip(stops[:-1], stops[1:]):
            if n0 == n1:
                continue
            key = (min(n0, n1), max(n0, n1))
            weight = (a1 - a0) + 1e-9
            if weight < best.get(key, np.inf):
                best[key] = weight
    if not best:
        return coo_matrix((nxt, nxt)).tocsr(), ids
    keys = np.array(list(best.keys()))
    vals = np.array(list(best.values()))
    mat = coo_matrix((np.r_[vals, vals], (np.r_[keys[:, 0], keys[:, 1]], np.r_[keys[:, 1], keys[:, 0]])),
                     shape=(nxt, nxt)).tocsr()
    return mat, ids


def _snap(g: PixGraph, pts: np.ndarray):
    """Nearest point on any edge polyline: returns (edge index, arc length, distance)."""
    a_list, b_list, edge_of, arc0 = [], [], [], []
    for e, (_, _, poly) in enumerate(g.edges):
        seg = np.hypot(*np.diff(poly, axis=0).T)
        a_list.append(poly[:-1])
        b_list.append(poly[1:])
        edge_of.append(np.full(len(seg), e))
        arc0.append(np.r_[0.0, np.cumsum(seg)[:-1]])
    a = np.vstack(a_list)
    ab = np.vstack(b_list) - a
    edge_of = np.concatenate(edge_of)
    arc0 = np.concatenate(arc0)
    seg_len = np.hypot(ab[:, 0], ab[:, 1])
    l2 = np.where(seg_len > 0, seg_len ** 2, 1.0)
    ap = pts[:, None, :] - a[None]
    t = np.clip((ap * ab[None]).sum(2) / l2[None], 0.0, 1.0)
    diff = pts[:, None, :] - (a[None] + t[..., None] * ab[None])
    dist = np.hypot(diff[..., 0], diff[..., 1])
    j = dist.argmin(1)
    rows = np.arange(len(pts))
    return edge_of[j], arc0[j] + t[rows, j] * seg_len[j], dist[rows, j]


def apls_side(checked: PixGraph, other: PixGraph, snap_m: float, spacing: float, min_path: float) -> Optional[float]:
    inserts = [(e, arc) for e in range(len(checked.edges)) for arc in midpoints(float(checked.lengths[e]), spacing)]
    count = checked.n + len(inserts)
    if count < 2:
        return None
    mat, mid_ids = _augment(checked, inserts)
    ids = np.r_[np.arange(checked.n), mid_ids].astype(np.int64)
    d_c = np.atleast_2d(dijkstra(mat, directed=False, indices=ids))[:, ids]
    xy = np.vstack([checked.xy] + [_point_at(checked.edges[e][2], arc)[None] for e, arc in inserts])
    snapped = np.zeros(count, dtype=bool)
    d_o = np.full((count, count), np.inf)
    if other.edges:
        edge, arc, dist = _snap(other, xy)
        snapped = dist <= snap_m
        if snapped.any():
            where = np.nonzero(snapped)[0]
            mat_o, ins = _augment(other, [(edge[i], arc[i]) for i in where])
            d_o[np.ix_(where, where)] = np.atleast_2d(dijkstra(mat_o, directed=False, indices=ins))[:, ins]
    off = ~np.eye(count, dtype=bool)
    connected = np.isfinite(d_c) & off
    start_lost = connected & ~snapped[:, None]
    rest = connected & snapped[:, None] & (d_c >= min_path)
    lost = rest & (~snapped[None, :] | ~np.isfinite(d_o))
    ok = rest & ~lost
    total = int(start_lost.sum() + rest.sum())
    if total == 0:
        return None
    with np.errstate(invalid="ignore", divide="ignore"):
        pen = np.minimum(1.0, np.abs(d_c - d_o) / d_c)
    penalty = float(start_lost.sum() + lost.sum() + pen[ok].sum())
    return 1.0 - penalty / total


def apls_graphs(ref: PixGraph, pred: PixGraph, snap_m: float = 4.0, spacing: float = 10.0,
                min_path: float = 10.0) -> Optional[float]:
    """Symmetric APLS of one tile; None means the tile is skipped."""
    if ref.n == 0 and pred.n == 0:
        return None
    if ref.n == 0 or pred.n == 0:
        return 0.0
    part1 = apls_side(ref, pred, snap_m, spacing, min_path)
    if part1 is None:
        return None
    part2 = apls_side(pred, ref, snap_m, spacing, min_path)
    if part2 is None:
        part2 = 0.0
    if part1 <= 0 or part2 <= 0:
        return 0.0
    return 2.0 * part1 * part2 / (part1 + part2)


# ----------------------------------------------------------------------------
# TOPO
# ----------------------------------------------------------------------------
def points_around(g: PixGraph, origin: int, radius: float, interval: float) -> np.ndarray:
    d = np.hypot(g.xy[:, 0] - g.xy[origin, 0], g.xy[:, 1] - g.xy[origin, 1])
    inside = d <= radius
    adj = {}
    for e, (u, v, _) in enumerate(g.edges):
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, []).append(u)
    seen = {origin}
    stack = [origin]
    while stack:
        node = stack.pop()
        for other in adj.get(node, ()):
            if other not in seen and inside[other]:
                seen.add(other)
                stack.append(other)
    pts = [g.xy[k] for k in sorted(seen)]
    for e, (u, v, poly) in enumerate(g.edges):
        if u not in seen or v not in seen or g.lengths[e] < interval:
            continue
        if d[v] < d[u]:
            poly = poly[::-1]
        for arc in np.arange(interval, g.lengths[e], interval):
            pts.append(_point_at(poly, float(arc)))
    return np.array(pts, dtype=np.float64).reshape(-1, 2)


def topo_counts(ref: PixGraph, pred: PixGraph, radius: float = 60.0, interval: float = 10.0,
                hole: float = 4.0, seeds: Optional[Sequence[int]] = None) -> Tuple[int, int, int]:
    """(TP, FP, FN) summed over the seeds (default: every reference node)."""
    tp = fp = fn = 0
    for seed in (range(ref.n) if seeds is None else seeds):
        holes = points_around(ref, seed, radius, interval)
        if pred.n == 0:
            fn += len(holes)
            continue
        dist = np.hypot(pred.xy[:, 0] - ref.xy[seed, 0], pred.xy[:, 1] - ref.xy[seed, 1])
        origin = int(dist.argmin())
        if dist[origin] > hole:
            fn += len(holes)
            continue
        marbles = points_around(pred, origin, radius, interval)
        free = np.ones(len(holes), dtype=bool)
        hit = 0
        for m in marbles:
            dd = np.hypot(holes[:, 0] - m[0], holes[:, 1] - m[1])
            dd[~free] = np.inf
            k = int(dd.argmin()) if len(dd) else -1
            if k >= 0 and dd[k] <= hole:
                free[k] = False
                hit += 1
        tp += hit
        fp += len(marbles) - hit
        fn += len(holes) - hit
    return tp, fp, fn


# ----------------------------------------------------------------------------
# one tile
# ----------------------------------------------------------------------------
def score_tile_raster(pred_lines, ref_lines, mpp: float, hw: Tuple[int, int], cfg, mpp_apls: float = 0.0) -> dict:
    h, w = hw
    pred, ref = draw_mask(pred_lines, h, w), draw_mask(ref_lines, h, w)
    margin_m = float(getattr(cfg, "r_margin_m", 0.0))
    if margin_m > 0:                                   # the organiser's `border_margin_m`: an interior score
        k = int(math.ceil(margin_m / mpp))
        if 2 * k < min(h, w):
            pred, ref = pred[k:h - k, k:w - k], ref[k:h - k, k:w - k]
    hit_p, n_p, hit_r, n_r = line_counts(pred, ref, mpp, cfg.tol_m, getattr(cfg, "r_tol_px", 0.0))
    g_ref = mask_to_graph(drop_small_fragments(ref, mpp, cfg.r_frag_m), mpp)
    g_pred = mask_to_graph(drop_small_fragments(pred, mpp, cfg.r_frag_m), mpp)
    tp, fp, fn = topo_counts(g_ref, g_pred, cfg.r_radius_m, cfg.r_interval_m, cfg.r_hole_m)
    if mpp_apls and abs(mpp_apls - mpp) > 1e-9:        # leaderboard calibration: APLS behaves as if it used the true pixel size
        g_ref = mask_to_graph(drop_small_fragments(ref, mpp_apls, cfg.r_frag_m), mpp_apls)
        g_pred = mask_to_graph(drop_small_fragments(pred, mpp_apls, cfg.r_frag_m), mpp_apls)
    apls = apls_graphs(g_ref, g_pred, cfg.r_snap_m, cfg.r_mid_m, cfg.r_min_path_m)
    return {"hit_p": hit_p, "n_p": n_p, "hit_r": hit_r, "n_r": n_r, "apls": apls,
            "t_hit": tp, "t_pred": tp + fp, "t_ref": tp + fn}
