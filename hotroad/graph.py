"""Planar road graphs built from polylines: shortest paths, snapping and sampling.

Coordinates are plain floats; callers decide the unit (the metrics use metres).
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


class RoadGraph:
    """Undirected graph of straight segments between vertices."""

    def __init__(self, xy, seg):
        self.xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        seg = np.asarray(seg, dtype=np.int64).reshape(-1, 2)
        if len(seg):
            seg = np.sort(seg, axis=1)
            seg = seg[seg[:, 0] != seg[:, 1]]
            seg = np.unique(seg, axis=0)
        self.seg = seg
        self._csr = None

    # ---- construction --------------------------------------------------
    @classmethod
    def from_lines(cls, lines: Sequence[np.ndarray], scale: float = 1.0, snap: float = 1e-3) -> "RoadGraph":
        """Build from polylines. Vertices falling in the same `snap`-sized cell are merged,
        which is what joins roads that share a junction vertex."""
        index: Dict[Tuple[int, int], int] = {}
        xy: List[Tuple[float, float]] = []
        seg: List[Tuple[int, int]] = []
        inv = 1.0 / snap
        for ln in lines:
            ln = np.asarray(ln, dtype=np.float64)
            if ln.ndim != 2 or len(ln) < 2:
                continue
            prev = -1
            for x, y in ln[:, :2]:
                key = (int(round(x * inv)), int(round(y * inv)))
                i = index.get(key)
                if i is None:
                    i = len(xy)
                    index[key] = i
                    xy.append((x * scale, y * scale))
                if prev >= 0 and prev != i:
                    seg.append((prev, i))
                prev = i
        return cls(np.array(xy, dtype=np.float64).reshape(-1, 2), np.array(seg, dtype=np.int64).reshape(-1, 2))

    # ---- basic properties ----------------------------------------------
    @property
    def n(self) -> int:
        return len(self.xy)

    @property
    def m(self) -> int:
        return len(self.seg)

    @property
    def seg_len(self) -> np.ndarray:
        if self.m == 0:
            return np.zeros(0)
        d = self.xy[self.seg[:, 1]] - self.xy[self.seg[:, 0]]
        return np.hypot(d[:, 0], d[:, 1])

    @property
    def length(self) -> float:
        return float(self.seg_len.sum())

    def degree(self) -> np.ndarray:
        if self.m == 0:
            return np.zeros(self.n, dtype=np.int64)
        return np.bincount(self.seg.ravel(), minlength=self.n)

    # ---- shortest paths ------------------------------------------------
    def _matrix(self):
        if self._csr is None:
            w = np.maximum(self.seg_len, 1e-9)
            a, b = self.seg[:, 0], self.seg[:, 1]
            self._csr = coo_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), shape=(self.n, self.n)).tocsr()
        return self._csr

    def dist_from(self, sources) -> np.ndarray:
        """(len(sources), n) matrix of graph distances (inf when unreachable)."""
        sources = np.asarray(sources, dtype=np.int64)
        if len(sources) == 0 or self.n == 0:
            return np.zeros((len(sources), self.n))
        if self.m == 0:
            out = np.full((len(sources), self.n), np.inf)
            out[np.arange(len(sources)), sources] = 0.0
            return out
        return np.atleast_2d(dijkstra(self._matrix(), directed=False, indices=sources))

    # ---- geometry ------------------------------------------------------
    def project(self, pts):
        """Nearest point of the graph for every query point.

        Returns (segment index, parameter t in [0, 1], distance, projected xy)."""
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        count = len(pts)
        if count == 0 or self.m == 0:
            return (np.full(count, -1, dtype=np.int64), np.zeros(count),
                    np.full(count, np.inf), np.full((count, 2), np.nan))
        a = self.xy[self.seg[:, 0]]
        ab = self.xy[self.seg[:, 1]] - a
        l2 = np.maximum((ab ** 2).sum(1), 1e-18)
        seg_i = np.empty(count, dtype=np.int64)
        tt = np.empty(count)
        dd = np.empty(count)
        pp = np.empty((count, 2))
        step = max(1, 2_000_000 // max(self.m, 1))
        for s in range(0, count, step):
            q = pts[s:s + step]
            ap = q[:, None, :] - a[None]
            t = np.clip((ap * ab[None]).sum(2) / l2[None], 0.0, 1.0)
            proj = a[None] + t[..., None] * ab[None]
            diff = q[:, None, :] - proj
            d = np.hypot(diff[..., 0], diff[..., 1])
            j = d.argmin(1)
            r = np.arange(len(q))
            seg_i[s:s + step] = j
            tt[s:s + step] = t[r, j]
            dd[s:s + step] = d[r, j]
            pp[s:s + step] = proj[r, j]
        return seg_i, tt, dd, pp

    def insert(self, seg_idx, t, eps: float = 1e-7):
        """Split segments at parametric positions.

        Returns (new graph, vertex id of every inserted point). Vertex ids of the
        original graph stay valid in the new one."""
        seg_idx = np.asarray(seg_idx, dtype=np.int64)
        t = np.asarray(t, dtype=np.float64)
        out = np.empty(len(seg_idx), dtype=np.int64)
        if len(seg_idx) == 0:
            return self, out
        xy = [p for p in self.xy]
        keep = np.ones(self.m, dtype=bool)
        new_seg: List[Tuple[int, int]] = []
        lengths = self.seg_len
        order = np.lexsort((t, seg_idx))
        i = 0
        while i < len(order):
            s = int(seg_idx[order[i]])
            j = i
            while j < len(order) and seg_idx[order[j]] == s:
                j += 1
            a, b = int(self.seg[s, 0]), int(self.seg[s, 1])
            pa, pb = self.xy[a], self.xy[b]
            chain = [a]
            last_t = -1.0
            for k in order[i:j]:
                tk = float(t[k])
                d = tk * lengths[s]
                if d <= eps:
                    out[k] = a
                elif lengths[s] - d <= eps:
                    out[k] = b
                elif len(chain) > 1 and abs(tk - last_t) * lengths[s] <= eps:
                    out[k] = chain[-1]
                else:
                    v = len(xy)
                    xy.append(pa + tk * (pb - pa))
                    chain.append(v)
                    out[k] = v
                    last_t = tk
            chain.append(b)
            if len(chain) > 2:
                keep[s] = False
                new_seg.extend(zip(chain[:-1], chain[1:]))
            i = j
        seg = np.vstack([self.seg[keep], np.array(new_seg, dtype=np.int64).reshape(-1, 2)])
        return RoadGraph(np.array(xy), seg), out

    # ---- topology ------------------------------------------------------
    def chains(self) -> List[List[int]]:
        """Maximal vertex paths between vertices of degree != 2, plus isolated cycles."""
        if self.m == 0:
            return []
        adj: List[List[Tuple[int, int]]] = [[] for _ in range(self.n)]
        for k, (a, b) in enumerate(self.seg):
            adj[a].append((int(b), k))
            adj[b].append((int(a), k))
        deg = [len(x) for x in adj]
        used = np.zeros(self.m, dtype=bool)

        def walk(start: int, nxt: int, k: int) -> List[int]:
            path = [start, nxt]
            used[k] = True
            cur = nxt
            while deg[cur] == 2 and cur != start:
                (n1, k1), (n2, k2) = adj[cur]
                step_to, k_new = (n2, k2) if k1 == k else (n1, k1)
                if used[k_new]:
                    break
                used[k_new] = True
                k = k_new
                path.append(step_to)
                cur = step_to
            return path

        out: List[List[int]] = []
        for v in range(self.n):
            if deg[v] != 2 and deg[v] > 0:
                for nb, k in adj[v]:
                    if not used[k]:
                        out.append(walk(v, nb, k))
        for k in range(self.m):
            if not used[k]:
                out.append(walk(int(self.seg[k, 0]), int(self.seg[k, 1]), k))
        return out

    def sample(self, spacing: float, offset=None, min_one: bool = False):
        """Points every `spacing` along each chain, starting at `offset` (default: spacing).

        Returns (segment index, t, xy). With min_one, a chain too short to receive a
        point gets one at its middle."""
        seg_s: List[int] = []
        seg_t: List[float] = []
        pts: List[np.ndarray] = []
        if self.m == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros((0, 2))
        lookup = {(int(a), int(b)): k for k, (a, b) in enumerate(self.seg)}
        off = spacing if offset is None else offset
        for path in self.chains():
            p = self.xy[path]
            d = np.hypot(*np.diff(p, axis=0).T)
            cum = np.r_[0.0, np.cumsum(d)]
            total = cum[-1]
            pos = np.arange(off, total - 1e-9, spacing)
            if len(pos) == 0 and min_one:
                pos = np.array([0.5 * total])
            for s in pos:
                i = min(int(np.searchsorted(cum, s, side="right")) - 1, len(d) - 1)
                frac = (s - cum[i]) / max(d[i], 1e-12)
                u, w = path[i], path[i + 1]
                if u < w:
                    seg_s.append(lookup[(u, w)])
                    seg_t.append(frac)
                else:
                    seg_s.append(lookup[(w, u)])
                    seg_t.append(1.0 - frac)
                pts.append(p[i] + frac * (p[i + 1] - p[i]))
        return (np.array(seg_s, dtype=np.int64), np.array(seg_t, dtype=np.float64),
                np.array(pts, dtype=np.float64).reshape(-1, 2))
