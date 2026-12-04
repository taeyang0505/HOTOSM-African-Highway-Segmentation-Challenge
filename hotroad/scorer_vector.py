"""Vector scorer: an independent reimplementation of the organiser-side "scorer B".

Follows the public description of AbdelrahmanKatkat/hs-hot at HEAD f1d3010ec8
(scripts/score_roads.py) - see docs/SCORER_NOTES.md section 2. No code was copied.
Everything here is in metres; the tile is the square [0, size] x [0, size].
"""
from __future__ import annotations

import heapq
import math
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import shapely
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiLineString, box

from .graph import RoadGraph

EPS = 1e-8
LOOP_M, SPUR_M, MIN_COMPONENT_M = 2.0, 2.0, 5.0
STEP_M, FULL_M, ZERO_M = 0.2, 1.0, 2.0
SNAP_M, CONTROL_M, MIN_PATH_M = 4.0, 10.0, 10.0
RADIUS_M, SAMPLE_M, TOLERANCE_M = 30.0, 2.0, 4.0


# ----------------------------------------------------------------------------
# cleaning
# ----------------------------------------------------------------------------
def _parts(geom) -> List[LineString]:
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "LineString":
        return [geom] if geom.length > 0 else []
    return [g for g in getattr(geom, "geoms", []) if g.geom_type == "LineString" and g.length > 0]


def _short_route(a, b, ends, lengths, skip, limit: float) -> bool:
    """Is there a route from a to b over the roads not in `skip` no longer than `limit`?"""
    adj: Dict[tuple, List[Tuple[tuple, float]]] = {}
    for i, (p, q) in enumerate(ends):
        if i in skip:
            continue
        adj.setdefault(p, []).append((q, lengths[i]))
        adj.setdefault(q, []).append((p, lengths[i]))
    best = {a: 0.0}
    heap = [(0.0, a)]
    while heap:
        d, node = heapq.heappop(heap)
        if d > limit:
            return False
        if node == b:
            return True
        if d > best.get(node, math.inf):
            continue
        for other, w in adj.get(node, ()):
            nd = d + w
            if nd < best.get(other, math.inf):
                best[other] = nd
                heapq.heappush(heap, (nd, other))
    return False


def _clean_pass(roads: List[LineString]) -> set:
    n = len(roads)
    ends = [(tuple(r.coords[0]), tuple(r.coords[-1])) for r in roads]
    lengths = [r.length for r in roads]
    degree: Counter = Counter()
    for a, b in ends:
        degree[a] += 1
        degree[b] += 1
    dropped: set = set()
    for i in sorted(range(n), key=lambda k: (-lengths[k], k)):          # loops and bubbles
        if lengths[i] >= LOOP_M:
            continue
        a, b = ends[i]
        if a == b or _short_route(a, b, ends, lengths, dropped | {i}, min(lengths[i], LOOP_M - lengths[i]) + EPS):
            dropped.add(i)
    if dropped:
        return dropped
    used = set()
    for i in sorted(range(n), key=lambda k: (lengths[k], k)):           # spurs, one per junction per pass
        if lengths[i] >= SPUR_M:
            continue
        a, b = ends[i]
        for leaf, hub in ((a, b), (b, a)):
            if degree[leaf] == 1 and degree[hub] >= 3 and hub not in used:
                dropped.add(i)
                used.add(hub)
                break
    if dropped:
        return dropped
    parent = {}                                                         # small connected pieces

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in ends:
        parent[find(a)] = find(b)
    total: Counter = Counter()
    for (a, _), length in zip(ends, lengths):
        total[find(a)] += length
    return {i for i, (a, _) in enumerate(ends) if total[find(a)] < MIN_COMPONENT_M}


def clean_network(lines: Sequence[np.ndarray], size: float) -> List[LineString]:
    """Node, clip, merge, then repeatedly drop tiny loops, spurs under 2 m and pieces under 5 m."""
    parts = [LineString(np.asarray(ln, dtype=np.float64)) for ln in lines if len(ln) >= 2]
    parts = [p for p in parts if p.length > 0]
    if not parts:
        return []
    roads = _parts(shapely.line_merge(shapely.union_all(parts).intersection(box(0.0, 0.0, size, size))))
    for _ in range(200):
        if not roads:
            return []
        dropped = _clean_pass(roads)
        if not dropped:
            return roads
        keep = [r for i, r in enumerate(roads) if i not in dropped]
        roads = _parts(shapely.line_merge(MultiLineString(keep))) if keep else []
    raise RuntimeError("cleaning did not settle in 200 passes")


# ----------------------------------------------------------------------------
# scoring graph
# ----------------------------------------------------------------------------
class ScoreGraph:
    def __init__(self, roads: List[LineString]):
        index: Dict[Tuple[float, float], int] = {}
        xy: List[Tuple[float, float]] = []
        seg: List[Tuple[int, int]] = []
        control, samples = set(), []

        def node(p) -> int:
            key = (float(p[0]), float(p[1]))
            i = index.get(key)
            if i is None:
                i = len(xy)
                index[key] = i
                xy.append(key)
            return i

        for road in roads:
            coords = np.asarray(road.coords, dtype=np.float64)
            length = road.length
            cum = np.r_[0.0, np.cumsum(np.hypot(*np.diff(coords, axis=0).T))]
            n_ctrl = max(1, math.ceil(length / CONTROL_M))
            n_samp = max(1, math.ceil(length / SAMPLE_M))
            marks = [(float(c), 0, tuple(coords[k])) for k, c in enumerate(cum)]
            marks += [(k * length / n_ctrl, 1, None) for k in range(n_ctrl + 1)]
            marks += [((k + 0.5) * length / n_samp, 2, None) for k in range(n_samp)]
            marks.sort(key=lambda m: (m[0], m[1]))
            prev = -1
            for arc, kind, point in marks:
                if point is None:
                    if arc <= 0:
                        point = tuple(coords[0])
                    elif arc >= length:
                        point = tuple(coords[-1])
                    else:
                        p = road.interpolate(arc)
                        point = (p.x, p.y)
                i = node(point)
                if kind == 1:
                    control.add(i)
                elif kind == 2:
                    samples.append(i)
                if prev >= 0 and prev != i:
                    seg.append((prev, i))
                prev = i
        self.graph = RoadGraph(np.array(xy, dtype=np.float64).reshape(-1, 2), np.array(seg, dtype=np.int64).reshape(-1, 2))
        self.control = np.array(sorted(control), dtype=np.int64)
        self.samples = np.array(sorted(set(samples)), dtype=np.int64)

    @property
    def empty(self) -> bool:
        return self.graph.m == 0

    def snap(self, pts: np.ndarray, tol: float):
        """Returns (graph with the snapped points inserted, node id per point or -1)."""
        ids = -np.ones(len(pts), dtype=np.int64)
        if self.empty or len(pts) == 0:
            return self.graph, ids
        seg, t, dist, _ = self.graph.project(pts)
        ok = dist <= tol + EPS
        graph, new = self.graph.insert(seg[ok], t[ok], eps=EPS)
        ids[ok] = new
        return graph, ids


# ----------------------------------------------------------------------------
# line F1
# ----------------------------------------------------------------------------
def _pieces(roads: List[LineString]) -> Tuple[np.ndarray, np.ndarray]:
    mids, mass = [], []
    for road in roads:
        n = max(1, math.ceil(road.length / STEP_M))
        step = road.length / n
        pts = shapely.line_interpolate_point(road, (np.arange(n) + 0.5) * step)
        mids.append(np.column_stack([shapely.get_x(pts), shapely.get_y(pts)]))
        mass.append(np.full(n, step))
    if not mids:
        return np.zeros((0, 2)), np.zeros(0)
    return np.vstack(mids), np.concatenate(mass)


def line_counts(pred: List[LineString], ref: List[LineString]) -> Tuple[float, float, float]:
    """(matched length, predicted length, reference length) in metres."""
    p_mid, p_mass = _pieces(pred)
    r_mid, r_mass = _pieces(ref)
    p_len, r_len = float(p_mass.sum()), float(r_mass.sum())
    if len(p_mass) == 0 or len(r_mass) == 0:
        return 0.0, p_len, r_len
    pairs = cKDTree(p_mid).sparse_distance_matrix(cKDTree(r_mid), ZERO_M, output_type="coo_matrix")
    keep = pairs.data < ZERO_M
    rows, cols, dist = pairs.row[keep], pairs.col[keep], pairs.data[keep]
    if len(dist) == 0:
        return 0.0, p_len, r_len
    weight = np.where(dist <= FULL_M, 1.0, ZERO_M - dist)
    k = np.arange(len(dist))
    a_ub = coo_matrix((np.ones(2 * len(dist)), (np.r_[rows, len(p_mass) + cols], np.r_[k, k])),
                      shape=(len(p_mass) + len(r_mass), len(dist))).tocsr()
    res = linprog(-weight, A_ub=a_ub, b_ub=np.r_[p_mass, r_mass], bounds=(0, None), method="highs")
    credit = float(-res.fun) if res.status == 0 else 0.0
    return min(credit, p_len, r_len), p_len, r_len


# ----------------------------------------------------------------------------
# APLS and TOPO
# ----------------------------------------------------------------------------
def _apls_directed(source: ScoreGraph, target: ScoreGraph) -> Tuple[float, int]:
    ctrl = source.control
    if len(ctrl) < 2:
        return 0.0, 0
    d_s = source.graph.dist_from(ctrl)[:, ctrl]
    iu, ju = np.triu_indices(len(ctrl), 1)
    ls = d_s[iu, ju]
    ok = np.isfinite(ls) & (ls >= MIN_PATH_M - EPS)
    iu, ju, ls = iu[ok], ju[ok], ls[ok]
    if len(ls) == 0:
        return 0.0, 0
    graph, ids = target.snap(source.graph.xy[ctrl], SNAP_M)
    hit = ids >= 0
    credit = np.zeros(len(ls))
    if hit.any():
        where = np.nonzero(hit)[0]
        d_t = np.full((len(ctrl), len(ctrl)), np.inf)
        d_t[np.ix_(where, where)] = np.atleast_2d(graph.dist_from(ids[where]))[:, ids[where]]
        lt = d_t[iu, ju]
        fin = np.isfinite(lt)
        credit[fin] = np.maximum(0.0, 1.0 - np.abs(ls[fin] - lt[fin]) / ls[fin])
    return float(credit.sum()), int(len(ls))


def apls_tile(ref: ScoreGraph, pred: ScoreGraph) -> Optional[float]:
    credit, pairs = _apls_directed(ref, pred)
    if pairs == 0:
        return None                                   # nothing to route in the reference: tile skipped
    part1 = credit / pairs
    credit2, pairs2 = _apls_directed(pred, ref)
    part2 = credit2 / pairs2 if pairs2 else 0.0
    if part1 <= 0 or part2 <= 0:
        return 0.0
    return 2.0 * part1 * part2 / (part1 + part2)


def _topo_directed(source: ScoreGraph, target: ScoreGraph) -> Tuple[int, int]:
    """(holes, matched) summed over the source's control points."""
    ctrl, samp = source.control, source.samples
    if len(ctrl) == 0 or len(samp) == 0:
        return 0, 0
    reach_s = np.atleast_2d(source.graph.dist_from(ctrl))[:, samp] <= RADIUS_M + EPS
    holes = int(reach_s.sum())
    if target.empty or len(target.samples) == 0:
        return holes, 0
    graph, ids = target.snap(source.graph.xy[ctrl], SNAP_M)
    where = np.nonzero(ids >= 0)[0]
    if len(where) == 0:
        return holes, 0
    reach_t = np.atleast_2d(graph.dist_from(ids[where]))[:, target.samples] <= RADIUS_M + EPS
    s_xy, t_xy = source.graph.xy[samp], target.graph.xy[target.samples]
    matched = 0
    for row, origin in enumerate(where):
        h, m = s_xy[reach_s[origin]], t_xy[reach_t[row]]
        if len(h) == 0 or len(m) == 0:
            continue
        near = np.hypot(h[:, None, 0] - m[None, :, 0], h[:, None, 1] - m[None, :, 1]) <= TOLERANCE_M + EPS
        if near.any():
            matched += int((maximum_bipartite_matching(csr_matrix(near), perm_type="column") >= 0).sum())
    return holes, matched


# ----------------------------------------------------------------------------
# one tile
# ----------------------------------------------------------------------------
def score_roads(pred_lines: Sequence[np.ndarray], ref_lines: Sequence[np.ndarray], size: float) -> dict:
    """Per-tile counts for inputs already in metres."""
    pred, ref = clean_network(pred_lines, size), clean_network(ref_lines, size)
    credit, p_len, r_len = line_counts(pred, ref)
    g_pred, g_ref = ScoreGraph(pred), ScoreGraph(ref)
    ref_holes, ref_matched = _topo_directed(g_ref, g_pred)
    pred_holes, pred_matched = _topo_directed(g_pred, g_ref)
    return {"hit_p": credit, "n_p": p_len, "hit_r": credit, "n_r": r_len, "apls": apls_tile(g_ref, g_pred),
            "t_hit_p": pred_matched, "t_pred": pred_holes, "t_hit_r": ref_matched, "t_ref": ref_holes,
            "t_hit": ref_matched, "controls_ref": int(len(g_ref.control))}


def score_tile_vector(pred_lines, ref_lines, mpp: float, hw: Tuple[int, int], cfg=None) -> dict:
    scale = float(mpp)
    return score_roads([np.asarray(ln, dtype=np.float64) * scale for ln in pred_lines],
                       [np.asarray(ln, dtype=np.float64) * scale for ln in ref_lines], hw[1] * scale)
