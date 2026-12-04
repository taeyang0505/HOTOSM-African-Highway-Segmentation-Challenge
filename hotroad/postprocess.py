"""Probability map -> road centreline graph -> list of polylines (tile pixel coordinates).

Pipeline: (upsample) -> threshold -> clean -> thin -> pixel graph -> prune spurs ->
drop specks -> bridge dead ends -> extend to the tile border -> smooth + simplify.
All length parameters ending in _m are metres and are converted with the tile's
metres-per-pixel; parameters ending in _px are native tile pixels.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from shapely.geometry import LineString, box
from shapely.geometry import Point as _Point

from .skeleton import skeleton_graph, thin
from .testlike import city_of


@dataclass
class PostCfg:
    channel_weights: Tuple[float, ...] = (1.0,)  # how output channels are blended into one map
    upscale: int = 2               # thin on an upsampled map for sub-pixel centrelines
    thr: float = 0.5
    thr_low: float = 0.0           # > 0: hysteresis, keep >= thr_low regions that contain a >= thr seed
    close_px: float = 0.0          # morphological closing radius
    min_area_px: float = 4.0       # drop blobs smaller than this before thinning
    pad_px: int = 3                # edge-replicated padding so skeletons run cleanly into the border
    spur_m: float = 3.0            # prune dangling twigs shorter than this at junctions
    merge_px: float = 2.5          # fuse junctions joined by an edge shorter than this
    min_len_m: float = 4.0         # drop connected pieces shorter than this ...
    min_len_border_m: float = 1.5  # ... unless they touch the tile border (clipped roads are short)
    bridge_m: float = 6.0          # connect a dead end to another road within this distance (0 = off)
    bridge_angle: float = 40.0     # max angle between the dead end's heading and the bridge
    bridge_prob: float = 0.15      # min mean probability under the bridge
    border_px: float = 2.5         # dead ends this close to the border are extended onto it
    dir_px: float = 6.0            # arc length used to estimate a dead end's heading
    smooth_px: float = 1.0         # gaussian sigma along the path (0 = off)
    simplify_px: float = 0.35      # Douglas-Peucker tolerance
    # tile-level gates: a wrong road on a tile whose reference is empty zeroes that tile's
    # APLS, so it can pay to output nothing when the evidence for any road is weak
    gate_presence: float = 0.0     # output EMPTY when the model's tile-presence probability is below this
    tile_min_len_m: float = 0.0    # output EMPTY when the whole tile holds less road than this
    # second chance for tiles that would be EMPTY: where the scorer skips tiles with an empty
    # reference (vector scorer), a plausible guess costs little and a missed road costs the tile's APLS
    rescue_thr: float = 0.0        # > 0: redo an empty tile with this threshold ...
    rescue_channel_weights: Tuple[float, ...] = (1.0, 0.0)   # ... on this channel blend (default: the wide band)
    rescue_min_len_m: float = 8.0  # ... keeping pieces at least this long
    rescue_keep: int = 1           # ... and only the N longest connected pieces (0 = all)
    rescue_presence: float = 0.0   # ... if the tile-presence probability is at least this
    # junction straightening: a thinned band meets a side branch early - the skeleton of a Y bends into the
    # acute angle and the junction ends up metres from where the two centrelines cross (which is where a
    # mapper puts it, and where the scorer's TOPO looks for a node within 4 m)
    junction_near_m: float = 0.0   # > 0: refit each junction from its branches beyond this distance ...
    junction_far_m: float = 14.0   # ... up to this distance (straight-line fit per branch)
    junction_move_m: float = 5.0   # ... unless the junction would move farther than this
    # constant (dx, dy) in metres added to every line of a city's tiles (city from metres-per-pixel):
    # corrects a registration offset between that city's reference lines and its imagery
    city_shift_m: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    # side-road starts: prune_spurs deletes a short side twig together with its junction. Where the twig was long
    # enough to be the start of a real side road (not a thinning hair), keep its first pixels: the junction is
    # what the label graph has there, and the scorer's TOPO starts its walks at junctions (docs/LB_CALIBRATION.md)
    twig_px: float = 0.0           # > 0: length of the kept start of a pruned side twig (0 = off)
    twig_min_m: float = 3.0        # ... if the pruned twig was at least this long
    twig_prob: float = 0.0         # ... and the mean probability along it was at least this
    twig_node_px: float = 12.0     # ... and the output has no junction / line end within this distance already
    twig_snap_px: float = 4.0      # ... and its junction still lies on an output line (within this distance)
    # junctions predicted by the network (a channel trained on hotroad.raster.junction_target): where one lies on an
    # output line that has no node there, a twig_px long side twig marks the branch the road map could not trace
    junction_channel: int = -1     # index of that channel in the probability array (-1 = none)
    junction_thr: float = 0.5      # a junction is a local maximum of the channel at least this high
    junction_snap_px: float = 6.0  # ... within this distance of an output line
    # wide-gated mask: where the wide band (channel 0) is at least gate_wide, the narrow band (channel 1) only has to reach
    # gate_narrow - a road that is certainly there but whose label position is uncertain keeps a low narrow peak (0 = off)
    gate_wide: float = 0.0
    gate_narrow: float = 0.0
    # (2026-12-03, external review) merge junctions again after straightening them, so two 3-way nodes 1-2 px apart do not
    # become a 2x2 pixel block the scorer reads as one node (0 = off)
    remerge_px: float = 0.0
    # drop pieces shorter than this (px) that the cut to the tile leaves at its border (0 = only min_len_border_m)
    clip_min_px: float = 0.0
    # (2026-12-03) curved gap closing: after the straight bridges, link a dead end to another road along the cheapest
    # path through the probability map (cost 1/p), if that path is at most geo_m long, its mean probability at least
    # geo_prob and its end lies within geo_angle of the dead end's heading (0 = off)
    geo_m: float = 0.0
    geo_prob: float = 0.2
    geo_angle: float = 70.0
    # (2026-12-03) learned gap closing (hotroad/links.py): a classifier trained on out-of-fold predictions decides which
    # dead end to link to which road, in place of the straight-bridge rule (bridge_m etc. are then not used; "" = off)
    link_model: str = ""
    link_thr: float = 0.5
    link_gap_m: float = 30.0
    # (2026-12-04, external review) order of the short-piece drop: by default pieces shorter than min_len_m are dropped
    # BEFORE gap closing, so two 25 m halves of one broken road are gone before a bridge could join them. > 0: drop only
    # pieces shorter than this before gap closing and apply min_len_m after it (0 = off, the old order)
    pre_min_len_m: float = 0.0
    ndigits: int = 2
    max_vertices: int = 4096

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "PostCfg":
        d = dict(d or {})
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown post-processing keys: {sorted(unknown)}")
        for key in ("channel_weights", "rescue_channel_weights"):
            if key in d:
                d[key] = tuple(float(v) for v in d[key])
        if "city_shift_m" in d:
            d["city_shift_m"] = {str(k): (float(v[0]), float(v[1])) for k, v in (d["city_shift_m"] or {}).items()}
        return cls(**d)

    def to_dict(self) -> dict:
        d = asdict(self)
        for key in ("channel_weights", "rescue_channel_weights"):
            d[key] = list(d[key])
        d["city_shift_m"] = {k: list(v) for k, v in d["city_shift_m"].items()}
        return d


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def blend_channels(prob: np.ndarray, weights: Sequence[float]) -> np.ndarray:
    prob = np.asarray(prob, dtype=np.float32)
    if prob.ndim == 2:
        return prob
    w = np.asarray(weights, dtype=np.float32)[: prob.shape[0]]
    if w.sum() <= 0:
        raise ValueError("channel_weights must have a positive sum")
    return np.tensordot(w / w.sum(), prob[: len(w)], axes=1)


def _polyline_length(p: np.ndarray) -> float:
    if len(p) < 2:
        return 0.0
    d = np.diff(p, axis=0)
    return float(np.hypot(d[:, 0], d[:, 1]).sum())


def _heading(path: np.ndarray, arc: float) -> Optional[np.ndarray]:
    """Unit direction in which a path arrives at its last point."""
    if len(path) < 2:
        return None
    end = path[-1]
    back = path[::-1]
    seg = np.hypot(*np.diff(back, axis=0).T)
    cum = np.cumsum(seg)
    k = int(np.searchsorted(cum, arc))
    ref = back[min(k + 1, len(back) - 1)]
    v = end - ref
    norm = float(np.hypot(v[0], v[1]))
    return v / norm if norm > 1e-9 else None


def _mean_prob(prob: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    n = max(2, int(np.hypot(*(b - a)) * 2) + 1)
    t = np.linspace(0.0, 1.0, n)[:, None]
    pts = a[None] * (1 - t) + b[None] * t
    xi = np.clip(np.floor(pts[:, 0]).astype(int), 0, prob.shape[1] - 1)
    yi = np.clip(np.floor(pts[:, 1]).astype(int), 0, prob.shape[0] - 1)
    return float(prob[yi, xi].mean())


class LineGraph:
    """Mutable graph whose edges carry dense polylines (native pixel coordinates)."""

    def __init__(self, node_xy: np.ndarray, edges, hw: Tuple[int, int]):
        self.H, self.W = hw
        self.xy: Dict[int, np.ndarray] = {i: np.asarray(p, dtype=np.float64) for i, p in enumerate(node_xy)}
        self.inc: Dict[int, List[int]] = {i: [] for i in self.xy}
        self.edges: Dict[int, list] = {}
        self._next_node = len(self.xy)
        self._next_edge = 0
        self.pruned: List[np.ndarray] = []       # twigs removed by prune_spurs: dense path from the junction outwards
        self.dropped: List[List[np.ndarray]] = []  # components removed by drop_small: their edge paths
        for a, b, path in edges:
            self._add(int(a), int(b), np.asarray(path, dtype=np.float64))
        for node in [k for k, v in self.inc.items() if not v]:
            self._drop_node(node)

    # ---- primitives ----------------------------------------------------
    def _add(self, a: int, b: int, path: np.ndarray) -> int:
        e = self._next_edge
        self._next_edge += 1
        self.edges[e] = [a, b, path]
        self.inc[a].append(e)
        self.inc[b].append(e)
        return e

    def _drop_node(self, node: int) -> None:
        self.inc.pop(node, None)
        self.xy.pop(node, None)

    def _remove(self, e: int) -> None:
        a, b, _ = self.edges.pop(e)
        self.inc[a].remove(e)
        self.inc[b].remove(e)
        for node in {a, b}:
            if not self.inc[node]:
                self._drop_node(node)

    def deg(self, node: int) -> int:
        return len(self.inc.get(node, ()))

    def length(self, e: int) -> float:
        return _polyline_length(self.edges[e][2])

    def _other(self, e: int, node: int) -> int:
        a, b, _ = self.edges[e]
        return a if b == node else b

    def _toward(self, e: int, node: int) -> np.ndarray:
        """Edge path oriented so that it ends at `node`."""
        a, b, path = self.edges[e]
        return path if b == node else path[::-1]

    def near_border(self, p: np.ndarray, margin: float) -> bool:
        return bool(p[0] <= margin or p[1] <= margin or p[0] >= self.W - margin or p[1] >= self.H - margin)

    def _merge(self, node: int) -> None:
        """Dissolve a degree-2 node, joining its two edges into one."""
        inc = self.inc.get(node)
        if inc is None or len(inc) != 2 or inc[0] == inc[1]:
            return
        e1, e2 = inc
        o1, o2 = self._other(e1, node), self._other(e2, node)
        path = np.vstack([self._toward(e1, node), self._toward(e2, node)[::-1][1:]])
        self._add(o1, o2, path)
        self._remove(e1)
        self._remove(e2)

    def _split(self, e: int, k: int) -> int:
        a, b, path = self.edges[e]
        node = self._next_node
        self._next_node += 1
        self.xy[node] = path[k].copy()
        self.inc[node] = []
        self._add(a, node, path[: k + 1].copy())
        self._add(node, b, path[k:].copy())
        self._remove(e)
        return node

    # ---- cleaning ------------------------------------------------------
    def prune_spurs(self, max_len: float, border: float, rounds: int = 4) -> None:
        if max_len <= 0:
            return
        for _ in range(rounds):
            changed = False
            for e in sorted(self.edges):
                if e not in self.edges:
                    continue
                a, b, _ = self.edges[e]
                if a == b:
                    if self.length(e) < max_len:
                        self._remove(e)
                        if a in self.inc and self.deg(a) == 2:
                            self._merge(a)
                        changed = True
                    continue
                da, db = self.deg(a), self.deg(b)
                if (da == 1) == (db == 1) or max(da, db) < 3:
                    continue
                leaf, hub = (a, b) if da == 1 else (b, a)
                if self.near_border(self.xy[leaf], border) or self.length(e) >= max_len:
                    continue
                self.pruned.append(self._toward(e, hub)[::-1].copy())
                self._remove(e)
                if hub in self.inc and self.deg(hub) == 2:
                    self._merge(hub)
                changed = True
            if not changed:
                break

    def contract_short(self, max_len: float) -> None:
        """Fuse two junctions joined by a very short edge (a thinning artefact at wide crossings)."""
        if max_len <= 0:
            return
        for e in sorted(self.edges):
            if e not in self.edges:
                continue
            a, b, _ = self.edges[e]
            if a == b or self.deg(a) < 3 or self.deg(b) < 3 or self.length(e) >= max_len:
                continue
            mid = 0.5 * (self.xy[a] + self.xy[b])
            self._remove(e)                      # both ends keep their other edges
            for f in list(self.inc[b]):
                fa, fb, fp = self.edges[f]
                self.edges[f] = [a if fa == b else fa, a if fb == b else fb, fp]
                self.inc[a].append(f)
            self._drop_node(b)
            self.xy[a] = mid
            for f in set(self.inc[a]):
                fa, fb, fp = self.edges[f]
                if fa == a:
                    fp[0] = mid
                if fb == a:
                    fp[-1] = mid

    def components(self) -> List[List[int]]:
        seen, out = set(), []
        for start in sorted(self.inc):
            if start in seen:
                continue
            stack, comp_edges = [start], set()
            seen.add(start)
            while stack:
                node = stack.pop()
                for e in self.inc[node]:
                    comp_edges.add(e)
                    other = self._other(e, node)
                    if other not in seen:
                        seen.add(other)
                        stack.append(other)
            out.append(sorted(comp_edges))
        return out

    def drop_small(self, min_len: float, min_len_border: float, border: float) -> None:
        for comp in self.components():
            total = sum(self.length(e) for e in comp)
            nodes = {n for e in comp for n in self.edges[e][:2]}
            on_border = any(self.near_border(self.xy[n], border) for n in nodes)
            if total < (min_len_border if on_border else min_len):
                self.dropped.append([self.edges[e][2].copy() for e in comp if e in self.edges])
                for e in comp:
                    if e in self.edges:
                        self._remove(e)

    # ---- junction geometry ---------------------------------------------
    def straighten_junctions(self, near: float, far: float, max_move: float) -> int:
        """Move every junction to the least-squares crossing point of its branches' straight extensions.

        For each branch a straight line is fitted to the stretch between `near` and `far` pixels of arc
        length from the junction; the first `near` pixels of the branch are replaced by a straight segment
        to the new junction. Branches too short to give a direction just follow the junction. Returns the
        number of junctions moved."""
        if near <= 0:
            return 0
        moved = 0
        for node in sorted(n for n in list(self.inc) if self.deg(n) >= 3):
            if node not in self.inc:
                continue
            fits, plan = [], []
            for e in dict.fromkeys(self.inc[node]):
                a, b, path = self.edges[e]
                if a == b:
                    continue
                p = path if a == node else path[::-1]
                cum = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
                total = float(cum[-1])
                if total < near + 3.0:
                    plan.append((e, None))
                    continue
                k1 = int(np.searchsorted(cum, near))
                k2 = min(max(int(np.searchsorted(cum, min(far, total))), k1 + 2), len(p) - 1)
                pts = p[k1:k2 + 1]
                if len(pts) < 3:
                    plan.append((e, None))
                    continue
                centre = pts.mean(axis=0)
                direction = np.linalg.svd(pts - centre, full_matrices=False)[2][0]
                fits.append((centre, direction))
                plan.append((e, k1))
            if len(fits) < 2:
                continue
            normal = np.zeros((2, 2))
            rhs = np.zeros(2)
            for centre, direction in fits:
                m = np.eye(2) - np.outer(direction, direction)
                normal += m
                rhs += m @ centre
            if np.linalg.cond(normal) > 30.0:              # branches (almost) parallel: no crossing point
                continue
            point = np.linalg.solve(normal, rhs)
            if float(np.hypot(*(point - self.xy[node]))) > max_move:
                continue
            if not (0.0 <= point[0] <= self.W and 0.0 <= point[1] <= self.H):
                continue
            for e, k1 in plan:
                a, b, path = self.edges[e]
                forward = a == node
                p = path if forward else path[::-1]
                if k1 is None:
                    q = p.copy()
                    q[0] = point
                else:
                    q = np.vstack([point, p[k1:]])
                self.edges[e][2] = q if forward else q[::-1]
            self.xy[node] = point
            moved += 1
        return moved

    # ---- connectivity --------------------------------------------------
    def bridge(self, max_gap: float, max_angle: float, prob: Optional[np.ndarray], min_prob: float,
               border: float, dir_len: float) -> int:
        """Connect dead ends to the nearest compatible point of another road."""
        if max_gap <= 0:
            return 0
        cos_min = float(np.cos(np.deg2rad(max_angle)))
        made = 0
        leaves = sorted(n for n in self.inc if self.deg(n) == 1 and not self.near_border(self.xy[n], border))
        for leaf in leaves:
            if leaf not in self.inc or self.deg(leaf) != 1:
                continue
            own = self.inc[leaf][0]
            head = _heading(self._toward(own, leaf), dir_len)
            if head is None:
                continue
            origin = self.xy[leaf]
            best = None
            for e, (a, b, path) in self.edges.items():
                if e == own:
                    continue
                v = path - origin
                dist = np.hypot(v[:, 0], v[:, 1])
                ok = (dist <= max_gap) & (dist > 1e-6)
                if not ok.any():
                    continue
                cosang = (v @ head) / np.maximum(dist, 1e-9)
                ok &= (cosang >= cos_min) | (dist <= 1.5)
                if not ok.any():
                    continue
                cost = np.where(ok, dist * (2.0 - cosang), np.inf)
                k = int(cost.argmin())
                if best is None or cost[k] < best[0]:
                    best = (float(cost[k]), e, k)
            if best is None:
                continue
            _, e, k = best
            a, b, path = self.edges[e]
            target = path[k]
            if prob is not None and min_prob > 0 and _mean_prob(prob, origin, target) < min_prob:
                continue
            end_node = a if k == 0 else b if k == len(path) - 1 else None
            if end_node is not None and end_node in (leaf, self._other(own, leaf)):
                continue                   # would only fold the dead end back onto its own road
            node = end_node if end_node is not None else self._split(e, k)
            self._add(leaf, node, np.vstack([origin, self.xy[node]]))
            made += 1
            self._merge(leaf)
            if node in self.inc and self.deg(node) == 2:
                self._merge(node)
        return made

    def bridge_geodesic(self, max_len: float, max_angle: float, prob: np.ndarray, min_prob: float,
                        border: float, dir_len: float) -> int:
        """Connect dead ends to another road along the cheapest path through the probability map (cost 1/p)."""
        from skimage.graph import MCP_Geometric
        if max_len <= 0:
            return 0
        H, W = prob.shape
        cost = 1.0 / np.clip(prob, 0.02, 1.0)
        cos_min = float(np.cos(np.deg2rad(max_angle)))
        r = int(np.ceil(max_len)) + 1
        made = 0
        leaves = sorted(n for n in self.inc if self.deg(n) == 1 and not self.near_border(self.xy[n], border))
        for leaf in leaves:
            if leaf not in self.inc or self.deg(leaf) != 1:
                continue
            own = self.inc[leaf][0]
            head = _heading(self._toward(own, leaf), dir_len)
            if head is None:
                continue
            x, y = self.xy[leaf]
            x0, x1 = max(0, int(x) - r), min(W, int(x) + r + 1)
            y0, y1 = max(0, int(y) - r), min(H, int(y) + r + 1)
            owner = -np.ones((y1 - y0, x1 - x0), dtype=np.int64)
            for e, (a, b, path) in self.edges.items():
                if e == own:
                    continue
                xi = np.round(path[:, 0]).astype(int) - x0
                yi = np.round(path[:, 1]).astype(int) - y0
                ok = (xi >= 0) & (xi < x1 - x0) & (yi >= 0) & (yi < y1 - y0)
                if not ok.any():
                    continue
                v = path[ok] - self.xy[leaf]
                dist = np.hypot(v[:, 0], v[:, 1])
                good = (dist > 1.5) & ((v @ head) / np.maximum(dist, 1e-9) >= cos_min)
                owner[yi[ok][good], xi[ok][good]] = e
            if not (owner >= 0).any():
                continue
            start = (int(round(y)) - y0, int(round(x)) - x0)
            if not (0 <= start[0] < y1 - y0 and 0 <= start[1] < x1 - x0):
                continue
            mcp = MCP_Geometric(cost[y0:y1, x0:x1])
            cum, _ = mcp.find_costs([start])
            cand = np.where(owner >= 0, cum, np.inf)
            k = np.unravel_index(int(np.argmin(cand)), cand.shape)
            if not np.isfinite(cand[k]):
                continue
            route = np.asarray(mcp.traceback(k), dtype=np.float64)[:, ::-1] + [x0, y0]      # (x, y)
            if len(route) < 2 or _polyline_length(route) > max_len:
                continue
            ri = np.clip(np.round(route).astype(int), 0, [W - 1, H - 1])
            if float(prob[ri[:, 1], ri[:, 0]].mean()) < min_prob:
                continue
            e = int(owner[k])
            a, b, path = self.edges[e]
            j = int(np.argmin(np.hypot(*(path - route[-1]).T)))
            end_node = a if j == 0 else b if j == len(path) - 1 else None
            if end_node is not None and end_node in (leaf, self._other(own, leaf)):
                continue
            node = end_node if end_node is not None else self._split(e, j)
            route[0] = self.xy[leaf]
            route = np.vstack([route[:-1], self.xy[node]]) if len(route) > 2 else np.vstack([route[0], self.xy[node]])
            self._add(leaf, node, route)
            made += 1
            self._merge(leaf)
            if node in self.inc and self.deg(node) == 2:
                self._merge(node)
        return made

    def extend_to_border(self, border: float, dir_len: float) -> None:
        if border <= 0:
            return
        for node in sorted(n for n in self.inc if self.deg(n) == 1):
            p = self.xy[node]
            if not self.near_border(p, border):
                continue
            e = self.inc[node][0]
            head = _heading(self._toward(e, node), dir_len)
            if head is None:
                continue
            hits = []
            if head[0] > 1e-9:
                hits.append((self.W - p[0]) / head[0])
            if head[0] < -1e-9:
                hits.append(-p[0] / head[0])
            if head[1] > 1e-9:
                hits.append((self.H - p[1]) / head[1])
            if head[1] < -1e-9:
                hits.append(-p[1] / head[1])
            hits = [t for t in hits if t >= 0]
            if not hits:
                continue
            t = min(hits)
            if t < 1e-6 or t > 2 * border + 1:
                continue                   # already on the border, or running along it
            q = np.clip(p + t * head, [0.0, 0.0], [float(self.W), float(self.H)])
            a, b, path = self.edges[e]
            self.edges[e][2] = np.vstack([path, q]) if b == node else np.vstack([q, path])
            self.xy[node] = q

    # ---- output --------------------------------------------------------
    def export(self, smooth_pts: float, simplify: float, ndigits: int, max_vertices: int) -> List[np.ndarray]:
        return export_paths([self.edges[e][2] for e in sorted(self.edges)], smooth_pts, simplify, ndigits, max_vertices,
                            self.W, self.H)


def export_paths(raw: Sequence[np.ndarray], smooth_pts: float, simplify: float, ndigits: int, max_vertices: int,
                 width: float, height: float) -> List[np.ndarray]:
    """Dense edge paths -> output polylines: smooth along the path, simplify, round, clip to the frame."""
    tol = simplify
    for _ in range(8):
        lines = []
        for path in raw:
            p = path.copy()
            if smooth_pts > 0 and len(p) >= 5:
                q = gaussian_filter1d(p, smooth_pts, axis=0, mode="nearest")
                q[0], q[-1] = p[0], p[-1]
                p = q
            if tol > 0 and len(p) > 2:
                p = np.asarray(LineString(p).simplify(tol, preserve_topology=False).coords)
            p = np.round(np.clip(p, [0.0, 0.0], [float(width), float(height)]), ndigits)
            keep = np.r_[True, np.any(np.diff(p, axis=0) != 0, axis=1)]
            p = p[keep]
            if len(p) >= 2:
                lines.append(p)
        if sum(len(p) for p in lines) <= max_vertices:
            return lines
        tol = max(tol, 0.25) * 1.6     # too many vertices: simplify harder and retry
    lines.sort(key=_polyline_length, reverse=True)
    out, budget = [], max_vertices
    for p in lines:
        if len(p) <= budget:
            out.append(p)
            budget -= len(p)
    return out


# ----------------------------------------------------------------------------
# public API
# ----------------------------------------------------------------------------
def prob_to_graph(prob: np.ndarray, mpp: float, cfg: PostCfg, presence: Optional[float] = None,
                  stop_at_links: bool = False):
    """stop_at_links: return (graph, narrow, wide) at the point where gaps are closed (for training hotroad.links)."""
    p = blend_channels(prob, cfg.channel_weights)
    h, w = p.shape
    u = max(1, int(cfg.upscale))
    pu = cv2.resize(p, (w * u, h * u), interpolation=cv2.INTER_CUBIC) if u > 1 else p
    mask = pu >= cfg.thr
    if cfg.gate_wide > 0 and prob.ndim == 3 and prob.shape[0] >= 2:
        wide, narrow = prob[0], prob[1]
        if u > 1:
            wide = cv2.resize(wide, (w * u, h * u), interpolation=cv2.INTER_CUBIC)
            narrow = cv2.resize(narrow, (w * u, h * u), interpolation=cv2.INTER_CUBIC)
        mask = mask | ((wide >= cfg.gate_wide) & (narrow >= cfg.gate_narrow))
    if 0 < cfg.thr_low < cfg.thr:
        count, lab = cv2.connectedComponents((pu >= cfg.thr_low).astype(np.uint8), connectivity=8)
        keep = np.zeros(count, dtype=bool)
        keep[np.unique(lab[mask])] = True
        keep[0] = False
        mask = keep[lab]
    if not mask.any():
        return None
    if cfg.close_px > 0:
        r = max(1, int(round(cfg.close_px * u)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0
    if cfg.min_area_px > 0:
        count, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        keep = stats[:, cv2.CC_STAT_AREA] >= cfg.min_area_px * u * u
        keep[0] = False
        mask = keep[lab]
        if not mask.any():
            return None
    pad = int(cfg.pad_px) * u
    skel = thin(np.pad(mask, pad, mode="edge") if pad else mask)
    if pad:
        skel = skel[pad:-pad, pad:-pad]
    node_xy, edges = skeleton_graph(skel)
    if not edges:
        return None
    graph = LineGraph(node_xy / u, [(a, b, path / u) for a, b, path in edges], (h, w))
    px = 1.0 / max(float(mpp), 1e-6)
    graph.prune_spurs(cfg.spur_m * px, cfg.border_px)
    graph.contract_short(cfg.merge_px)
    late = cfg.pre_min_len_m > 0 and not (stop_at_links or cfg.link_model)
    graph.drop_small((cfg.pre_min_len_m if late else cfg.min_len_m) * px, cfg.min_len_border_m * px, cfg.border_px)
    if stop_at_links or cfg.link_model:
        from . import links
        narrow = prob[-1] if prob.ndim == 3 else p
        wide = prob[0] if prob.ndim == 3 else p
        if stop_at_links:
            return graph, narrow, wide
        cands = links.candidates(graph, narrow, wide, float(mpp), cfg.link_gap_m * px, cfg.border_px, cfg.dir_px, presence)
        if cands and links.apply(graph, cands, links.score(cands, cfg.link_model), cfg.link_thr):
            graph.prune_spurs(cfg.spur_m * px, cfg.border_px)
    elif cfg.bridge_m > 0:
        graph.bridge(cfg.bridge_m * px, cfg.bridge_angle, p, cfg.bridge_prob, cfg.border_px, cfg.dir_px)
        graph.prune_spurs(cfg.spur_m * px, cfg.border_px)
    if cfg.geo_m > 0:
        if graph.bridge_geodesic(cfg.geo_m * px, cfg.geo_angle, p, cfg.geo_prob, cfg.border_px, cfg.dir_px):
            graph.prune_spurs(cfg.spur_m * px, cfg.border_px)
    if late:
        graph.drop_small(cfg.min_len_m * px, cfg.min_len_border_m * px, cfg.border_px)
    if cfg.junction_near_m > 0:
        graph.straighten_junctions(cfg.junction_near_m * px, cfg.junction_far_m * px, cfg.junction_move_m * px)
        if cfg.remerge_px > 0:
            graph.contract_short(cfg.remerge_px)
    graph.extend_to_border(cfg.border_px, cfg.dir_px)
    return graph


def twig_candidates(graph: "LineGraph", lines: Sequence[np.ndarray], prob: np.ndarray, mpp: float,
                    snap_px: float = 6.0, reach_px: float = 8.0) -> List[dict]:
    """Every twig prune_spurs removed whose junction still lies on an output line, with what is known about it.

    at       point of the output line nearest to the twig's junction (the twig would start here)
    dir      unit direction of the twig's first `reach_px` pixels
    len_px   length of the removed twig, len_m the same in metres
    p_mean   mean probability along the twig; p_ahead the same over the 12 px beyond its tip
    d_node   distance from `at` to the nearest junction or line end of the output
    angle    angle (degrees, 0..90) between the twig and the output line at `at`"""
    if not graph.pruned or not lines:
        return []
    geom = shapely_lines(lines)
    nodes = np.array([graph.xy[n] for n in graph.inc if graph.deg(n) != 2], dtype=np.float64).reshape(-1, 2)
    out = []
    for path in graph.pruned:
        if len(path) < 2:
            continue
        hub = path[0]
        s = geom.project(_Point(float(hub[0]), float(hub[1])))
        q = geom.interpolate(s)
        at = np.array([q.x, q.y])
        if float(np.hypot(*(at - hub))) > snap_px:
            continue
        seg = np.hypot(*np.diff(path, axis=0).T)
        cum = np.r_[0.0, np.cumsum(seg)]
        k = min(int(np.searchsorted(cum, reach_px)), len(path) - 1)
        v = path[max(k, 1)] - hub
        norm = float(np.hypot(*v))
        if norm < 1e-6:
            continue
        v = v / norm
        a, b = geom.interpolate(max(0.0, s - 3.0)), geom.interpolate(min(geom.length, s + 3.0))
        t = np.array([b.x - a.x, b.y - a.y])
        tn = float(np.hypot(*t))
        angle = float(np.degrees(np.arccos(np.clip(abs(float(v @ t)) / tn, 0.0, 1.0)))) if tn > 1e-6 else 90.0
        tip = path[-1]
        out.append({"at": at, "dir": v, "len_px": float(cum[-1]), "len_m": float(cum[-1]) * mpp,
                    "p_mean": float(np.mean([_mean_prob(prob, path[i], path[i + 1]) for i in range(len(path) - 1)])),
                    "p_ahead": _mean_prob(prob, tip, tip + 12.0 * v),
                    "d_node": float(np.hypot(nodes[:, 0] - at[0], nodes[:, 1] - at[1]).min()) if len(nodes) else 1e9,
                    "angle": angle})
    return out


def shapely_lines(lines: Sequence[np.ndarray]) -> "_Chain":
    """All lines as one geometry whose `project` / `interpolate` run along them in order."""
    return _Chain([np.asarray(ln, dtype=np.float64) for ln in lines if len(ln) >= 2])


class _Chain:
    """Minimal `project` / `interpolate` over several polylines (shapely's MultiLineString.project is per part)."""

    def __init__(self, lines):
        self.parts = [LineString(ln) for ln in lines]
        self.start = np.r_[0.0, np.cumsum([p.length for p in self.parts])]
        self.length = float(self.start[-1])

    def project(self, pt) -> float:
        k = int(np.argmin([p.distance(pt) for p in self.parts]))
        return float(self.start[k] + self.parts[k].project(pt))

    def interpolate(self, s: float):
        k = int(np.clip(np.searchsorted(self.start, s, side="right") - 1, 0, len(self.parts) - 1))
        return self.parts[k].interpolate(float(np.clip(s - self.start[k], 0.0, self.parts[k].length)))


def pick_twigs(cands: Sequence[dict], cfg: PostCfg) -> List[np.ndarray]:
    """The twig starts cfg asks for, longest twig first; one per `twig_node_px` neighbourhood."""
    if cfg.twig_px <= 0:
        return []
    out, taken = [], []
    for c in sorted(cands, key=lambda c: -c["len_px"]):
        if c["len_m"] < cfg.twig_min_m or c["p_mean"] < cfg.twig_prob or c["d_node"] < cfg.twig_node_px:
            continue
        if any(float(np.hypot(*(c["at"] - o))) < cfg.twig_node_px for o in taken):
            continue
        taken.append(c["at"])
        out.append(np.stack([c["at"], c["at"] + cfg.twig_px * c["dir"]]))
    return out


def junction_peaks(jmap: np.ndarray, thr: float, size: int = 9) -> np.ndarray:
    """(N, 3) x, y, probability of the local maxima of a junction map, strongest first."""
    peak = cv2.dilate(jmap, np.ones((size, size), np.uint8))
    ys, xs = np.nonzero((jmap >= peak - 1e-9) & (jmap >= thr))
    out = np.stack([xs + 0.5, ys + 0.5, jmap[ys, xs]], axis=1) if len(ys) else np.zeros((0, 3))
    return out[np.argsort(-out[:, 2])]


def junction_twigs(graph: "LineGraph", lines: Sequence[np.ndarray], jmap: np.ndarray, cfg: PostCfg) -> List[np.ndarray]:
    """Short side twigs where the network predicts a junction on an output line that has no node nearby."""
    if not lines:
        return []
    geom = shapely_lines(lines)
    nodes = np.array([graph.xy[n] for n in graph.inc if graph.deg(n) != 2], dtype=np.float64).reshape(-1, 2)
    out, taken = [], []
    for x, y, _ in junction_peaks(np.ascontiguousarray(jmap, dtype=np.float32), cfg.junction_thr):
        p = np.array([x, y])
        s = geom.project(_Point(float(x), float(y)))
        q = geom.interpolate(s)
        at = np.array([q.x, q.y])
        gap = float(np.hypot(*(p - at)))
        if gap > cfg.junction_snap_px:
            continue
        if len(nodes) and float(np.hypot(nodes[:, 0] - at[0], nodes[:, 1] - at[1]).min()) < cfg.twig_node_px:
            continue
        if any(float(np.hypot(*(at - o))) < cfg.twig_node_px for o in taken):
            continue
        a, b = geom.interpolate(max(0.0, s - 3.0)), geom.interpolate(min(geom.length, s + 3.0))
        t = np.array([b.x - a.x, b.y - a.y])
        if float(np.hypot(*t)) < 1e-6:
            continue
        n = np.array([-t[1], t[0]]) / float(np.hypot(*t))
        if gap > 0.75 and float((p - at) @ n) < 0:               # towards the side the predicted junction lies on
            n = -n
        taken.append(at)
        out.append(np.stack([at, at + cfg.twig_px * n]))
    return out


def prob_to_lines(prob: np.ndarray, mpp: float, cfg: Optional[PostCfg] = None,
                  presence: Optional[float] = None, margin: int = 0, present=None,
                  debug: Optional[dict] = None) -> List[np.ndarray]:
    """(C, H, W) or (H, W) probabilities in [0, 1] -> list of (N, 2) polylines.

    debug: a dict that receives "twigs", every side-twig candidate (twig_candidates) in tile coordinates.

    uint8 input is read as probabilities scaled by 255 (the cache format).

    margin > 0 (context inference): `prob` holds the tile plus `margin` pixels of its surroundings on
    every side. The road graph is built on the whole window, so a road is judged with what lies just
    outside the tile, and the lines are then cut to the tile. `present` (3x3 booleans, [row][column],
    centre = the tile) says which neighbours supplied imagery; a side without one is filled by repeating
    the tile's own border, which is what the single-tile path does everywhere."""
    cfg = cfg or PostCfg()
    prob = np.asarray(prob)
    if prob.dtype == np.uint8:
        prob = prob.astype(np.float32) / 255.0
    margin = int(margin)
    if margin > 0:
        prob = _fill_missing_sides(prob, margin, present)
    known = presence is not None and np.isfinite(presence)
    graph = None
    if not (known and presence < cfg.gate_presence):
        graph = prob_to_graph(prob, mpp, cfg, presence)
        if graph is not None and (not graph.edges or (margin == 0 and
                cfg.tile_min_len_m > 0 and sum(graph.length(e) for e in graph.edges) * mpp < cfg.tile_min_len_m)):
            graph = None
    may_rescue = cfg.rescue_thr > 0 and not (known and presence < cfg.rescue_presence)
    if graph is None and margin == 0 and may_rescue:
        graph = _rescue(prob, mpp, cfg)
    if graph is None:
        # context mode: the rescue works on the whole window and is judged by what lands inside the tile
        return _rescue_ctx(prob, mpp, cfg, margin) if margin > 0 and may_rescue else []
    lines = graph.export(cfg.smooth_px * max(1, int(cfg.upscale)), cfg.simplify_px, cfg.ndigits, cfg.max_vertices)
    cands: List[dict] = []
    if (cfg.twig_px > 0 or debug is not None) and lines:
        cands = twig_candidates(graph, lines, blend_channels(prob, cfg.channel_weights), mpp, cfg.twig_snap_px)
        lines = lines + pick_twigs(cands, cfg)
    if cfg.junction_channel >= 0 and cfg.twig_px > 0 and lines and prob.ndim == 3 and prob.shape[0] > cfg.junction_channel:
        lines = lines + junction_twigs(graph, lines, prob[cfg.junction_channel], cfg)
    width, height = graph.W, graph.H
    if margin > 0:
        width, height = graph.W - 2 * margin, graph.H - 2 * margin
        lines = clip_lines(lines, margin, margin, margin + width, margin + height, cfg.ndigits,
                           min_len=max(cfg.min_len_border_m / max(float(mpp), 1e-6), cfg.clip_min_px))
        if not lines or (cfg.tile_min_len_m > 0 and sum(_polyline_length(ln) for ln in lines) * mpp < cfg.tile_min_len_m):
            return _rescue_ctx(prob, mpp, cfg, margin) if may_rescue else []
    shift = cfg.city_shift_m.get(city_of(mpp)) if cfg.city_shift_m else None
    if shift is not None and (shift[0] or shift[1]):
        lines = shift_lines(lines, np.asarray(shift, dtype=np.float64) / mpp, width, height, cfg.ndigits)
    if debug is not None:
        move = np.asarray(shift, dtype=np.float64) / mpp if shift is not None else np.zeros(2)
        debug["twigs"] = [{**c, "at": c["at"] - margin + move} for c in cands]
    return lines


def dropped_pieces(prob: np.ndarray, mpp: float, cfg: Optional[PostCfg] = None, presence: Optional[float] = None,
                   margin: int = 0, present=None) -> List[dict]:
    """What the length and tile rules of prob_to_lines throw away, as candidate pieces in tile coordinates.

    A piece is one connected component of the road graph. Three rules remove whole components:
      short   drop_small: shorter than min_len_m and not touching the window border
      tile    the tile's total road length is under tile_min_len_m
      gate    the tile-presence probability is under gate_presence
    Each piece: lines (as prob_to_lines would output them), rule, len_m (inside the tile), n_lines, border (touches the
    tile frame), p_narrow / p_low (mean and 10th percentile of the last channel along it), p_wide (mean of the first)."""
    cfg = cfg or PostCfg()
    prob = np.asarray(prob)
    if prob.dtype == np.uint8:
        prob = prob.astype(np.float32) / 255.0
    margin = int(margin)
    if margin > 0:
        prob = _fill_missing_sides(prob, margin, present)
    graph = prob_to_graph(prob, mpp, cfg)
    if graph is None:
        return []
    known = presence is not None and np.isfinite(presence)
    gated = bool(known and presence < cfg.gate_presence)
    width, height = graph.W - 2 * margin, graph.H - 2 * margin
    shift = cfg.city_shift_m.get(city_of(mpp)) if cfg.city_shift_m else None
    chans = prob if prob.ndim == 3 else prob[None]

    def finish(paths):
        lines = export_paths(paths, cfg.smooth_px * max(1, int(cfg.upscale)), cfg.simplify_px, cfg.ndigits, cfg.max_vertices,
                             graph.W, graph.H)
        if margin > 0:
            lines = clip_lines(lines, margin, margin, margin + width, margin + height, cfg.ndigits,
                               min_len=cfg.min_len_border_m / max(float(mpp), 1e-6))
        if shift is not None and (shift[0] or shift[1]):
            lines = shift_lines(lines, np.asarray(shift, dtype=np.float64) / mpp, width, height, cfg.ndigits)
        return lines

    def describe(paths, rule):
        lines = finish(paths)
        length = sum(_polyline_length(ln) for ln in lines) * mpp
        if length <= 0:
            return None
        pts = np.vstack(paths)
        xi = np.clip(np.floor(pts[:, 0]).astype(int), 0, graph.W - 1)
        yi = np.clip(np.floor(pts[:, 1]).astype(int), 0, graph.H - 1)
        narrow, wide = chans[-1][yi, xi], chans[0][yi, xi]
        ends = np.array([ln[k] for ln in lines for k in (0, -1)])
        edge = float(np.min(np.minimum(np.minimum(ends[:, 0], ends[:, 1]), np.minimum(width - ends[:, 0], height - ends[:, 1]))))
        return {"lines": lines, "rule": rule, "len_m": float(length), "n_lines": len(lines), "border": bool(edge <= 1.0),
                "p_narrow": float(narrow.mean()), "p_low": float(np.percentile(narrow, 10)), "p_wide": float(wide.mean())}

    main = [[graph.edges[e][2] for e in comp] for comp in graph.components()]
    kept_len = sum(_polyline_length(ln) for ln in finish([q for comp in main for q in comp])) * mpp if main else 0.0
    tile_short = bool(cfg.tile_min_len_m > 0 and kept_len < cfg.tile_min_len_m)
    out = []
    if gated or tile_short:
        out += [describe(comp, "gate" if gated else "tile") for comp in main]
    out += [describe(comp, "short") for comp in graph.dropped]
    return [{**d, "gated": gated, "tile_short": tile_short} for d in out if d is not None]


def _fill_missing_sides(prob: np.ndarray, margin: int, present) -> np.ndarray:
    """Context window: where a neighbouring tile is unknown, repeat the tile's border outwards."""
    if present is None:
        return prob
    ok = np.asarray(present, dtype=bool).reshape(3, 3)
    out = np.array(prob, dtype=np.float32, copy=True)
    a, b = margin, out.shape[-1] - margin
    c, d = margin, out.shape[-2] - margin
    if not ok[1, 0]:
        out[..., :, :a] = out[..., :, a:a + 1]
    if not ok[1, 2]:
        out[..., :, b:] = out[..., :, b - 1:b]
    if not ok[0, 1]:
        out[..., :c, :] = out[..., c:c + 1, :]
    if not ok[2, 1]:
        out[..., d:, :] = out[..., d - 1:d, :]
    return out


def clip_lines(lines: Sequence[np.ndarray], x0: float, y0: float, x1: float, y1: float, ndigits: int = 2,
               min_len: float = 0.0) -> List[np.ndarray]:
    """Cut polylines to the box and move the box's corner to the origin."""
    frame = box(float(x0), float(y0), float(x1), float(y1))
    origin = np.array([x0, y0], dtype=np.float64)
    out: List[np.ndarray] = []
    for ln in lines:
        p = np.asarray(ln, dtype=np.float64)
        if len(p) < 2:
            continue
        geom = LineString(p).intersection(frame)
        for part in getattr(geom, "geoms", [geom]):
            if part.geom_type != "LineString" or part.length <= max(min_len, 0.0):
                continue
            c = np.round(np.asarray(part.coords, dtype=np.float64) - origin, ndigits)
            c = c[np.r_[True, np.any(np.diff(c, axis=0) != 0, axis=1)]]
            if len(c) >= 2:
                out.append(c)
    return out


def shift_lines(lines: Sequence[np.ndarray], shift_px, width: float, height: float, ndigits: int = 2) -> List[np.ndarray]:
    """Move polylines by shift_px and clip them to the tile.

    An end that sat on the tile border is first prolonged outwards, so the moved line still reaches the border."""
    shift_px = np.asarray(shift_px, dtype=np.float64)
    reach = float(np.hypot(*shift_px)) + 1.0
    frame = box(0.0, 0.0, float(width), float(height))
    out: List[np.ndarray] = []
    for ln in lines:
        p = np.asarray(ln, dtype=np.float64)
        if len(p) < 2:
            continue
        for end in (0, -1):
            q = p[end]
            if min(q[0], q[1], width - q[0], height - q[1]) > 1e-6:
                continue
            v = q - p[1 if end == 0 else -2]
            norm = float(np.hypot(v[0], v[1]))
            if norm > 1e-9:
                extra = q + v / norm * reach
                p = np.vstack([extra, p]) if end == 0 else np.vstack([p, extra])
        geom = LineString(p + shift_px).intersection(frame)
        for part in getattr(geom, "geoms", [geom]):
            if part.geom_type == "LineString" and part.length > 0:
                c = np.round(np.asarray(part.coords, dtype=np.float64), ndigits)
                c = c[np.r_[True, np.any(np.diff(c, axis=0) != 0, axis=1)]]
                if len(c) >= 2:
                    out.append(c)
    return out


def _rescue(prob: np.ndarray, mpp: float, cfg: PostCfg) -> Optional[LineGraph]:
    """Best guess for a tile that came out empty: a lower threshold, the longest pieces only."""
    weights = cfg.rescue_channel_weights if prob.ndim == 3 and prob.shape[0] > 1 else (1.0,)
    alt = replace(cfg, thr=cfg.rescue_thr, thr_low=0.0, channel_weights=tuple(weights), min_len_m=cfg.rescue_min_len_m,
                  min_len_border_m=min(cfg.min_len_border_m, cfg.rescue_min_len_m))
    graph = prob_to_graph(prob, mpp, alt)
    if graph is None or not graph.edges:
        return None
    comps = sorted(graph.components(), key=lambda c: -sum(graph.length(e) for e in c))
    if cfg.rescue_keep > 0:
        for comp in comps[cfg.rescue_keep:]:
            for e in comp:
                if e in graph.edges:
                    graph._remove(e)
    if not graph.edges or sum(graph.length(e) for e in graph.edges) * mpp < cfg.rescue_min_len_m:
        return None
    return graph


def _rescue_ctx(prob: np.ndarray, mpp: float, cfg: PostCfg, margin: int) -> List[np.ndarray]:
    """Context-mode rescue for a tile that came out empty: _rescue on the whole window, then cut to the tile.
    Kept only if at least rescue_min_len_m lands inside the tile; the city shift is applied as in prob_to_lines."""
    graph = _rescue(prob, mpp, cfg)
    if graph is None:
        return []
    lines = graph.export(cfg.smooth_px * max(1, int(cfg.upscale)), cfg.simplify_px, cfg.ndigits, cfg.max_vertices)
    width, height = graph.W - 2 * margin, graph.H - 2 * margin
    lines = clip_lines(lines, margin, margin, margin + width, margin + height, cfg.ndigits,
                       min_len=max(cfg.min_len_border_m / max(float(mpp), 1e-6), cfg.clip_min_px))
    if not lines or sum(_polyline_length(ln) for ln in lines) * mpp < cfg.rescue_min_len_m:
        return []
    shift = cfg.city_shift_m.get(city_of(mpp)) if cfg.city_shift_m else None
    if shift is not None and (shift[0] or shift[1]):
        lines = shift_lines(lines, np.asarray(shift, dtype=np.float64) / mpp, width, height, cfg.ndigits)
    return lines


def _lines_job(args):
    key, prob, mpp, cfg, presence, margin, present = args
    return key, prob_to_lines(prob, mpp, cfg, presence, margin, present)


def probs_to_lines(probs: Dict[str, np.ndarray], mpps: Dict[str, float], cfg: Optional[PostCfg] = None,
                   workers: int = 0, presence: Optional[Dict[str, float]] = None, margin: int = 0,
                   present: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, List[np.ndarray]]:
    cfg = cfg or PostCfg()
    jobs = [(k, v, float(mpps[k]), cfg, None if presence is None else presence.get(k), margin,
             None if present is None else present.get(k)) for k, v in probs.items()]
    if workers and len(jobs) > 64:
        from .par import worker_pool
        with worker_pool(workers) as pool:
            return dict(pool.map(_lines_job, jobs, chunksize=16))
    return dict(_lines_job(j) for j in jobs)
