"""Binary mask -> 1-px skeleton -> pixel graph (nodes + polyline edges)."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

import os

try:
    from skimage.morphology import skeletonize as _skeletonize
except Exception:  # pragma: no cover
    _skeletonize = None

_NB8 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def _zhang_suen(mask: np.ndarray) -> np.ndarray:
    """Fallback thinning when scikit-image is unavailable."""
    img = np.pad(mask.astype(np.uint8), 1)
    c = img[1:-1, 1:-1]
    nb = (img[:-2, 1:-1], img[:-2, 2:], img[1:-1, 2:], img[2:, 2:],
          img[2:, 1:-1], img[2:, :-2], img[1:-1, :-2], img[:-2, :-2])
    north, _, east, _, south, _, west, _ = nb
    while True:
        changed = False
        for a, b, cc, d in ((north, east, south, west), (east, north, west, south)):
            count = sum(nb)
            trans = sum((n == 0).astype(np.uint8) & m for n, m in zip(nb, nb[1:] + nb[:1]))
            kill = (c != 0) & (count >= 2) & (count <= 6) & (trans == 1) & (a * b * cc == 0) & (b * cc * d == 0)
            if kill.any():
                c[kill] = 0
                changed = True
        if not changed:
            return c.astype(bool)


def thin(mask: np.ndarray) -> np.ndarray:
    mask = np.ascontiguousarray(mask.astype(bool))
    if _skeletonize is not None:
        return _skeletonize(mask)
    # The fallback gives different line ends (2 px shorter), so gaps stop being bridged and scores move.
    # On 2026-12-01 a machine without scikit-image silently produced different lines; never again by accident.
    if os.environ.get("HOTROAD_THIN_FALLBACK") != "1":
        raise ImportError("scikit-image is required for thinning (pip install scikit-image==0.25.2); "
                          "set HOTROAD_THIN_FALLBACK=1 to use the built-in Zhang-Suen thinning instead")
    return _zhang_suen(mask)


def skeleton_graph(skel: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, int, np.ndarray]]]:
    """Turn a skeleton into a graph.

    Returns (node_xy, edges): node_xy is (N, 2) in corner-convention coordinates of the
    skeleton grid; each edge is (node a, node b, path) with path an (K, 2) array that
    starts exactly at node a and ends exactly at node b, so edges meeting at a junction
    share the same coordinate.
    """
    ys, xs = np.nonzero(skel)
    n = len(ys)
    if n == 0:
        return np.zeros((0, 2)), []
    hh, ww = skel.shape
    pad = np.zeros((hh + 2, ww + 2), dtype=bool)
    pad[1:-1, 1:-1] = skel
    idx = -np.ones((hh + 2, ww + 2), dtype=np.int64)
    idx[ys + 1, xs + 1] = np.arange(n)

    # 8-neighbour adjacency; a diagonal link is dropped when a 4-connected detour exists,
    # which turns staircase corners into plain degree-2 chains instead of fake junctions
    nbrs: List[List[int]] = [[] for _ in range(n)]
    py, px = ys + 1, xs + 1
    for dy, dx in _NB8:
        ok = pad[py + dy, px + dx]
        if dy and dx:
            ok = ok & ~(pad[py + dy, px] | pad[py, px + dx])
        src = np.nonzero(ok)[0]
        dst = idx[py[src] + dy, px[src] + dx]
        for a, b in zip(src.tolist(), dst.tolist()):
            nbrs[a].append(b)
    deg = np.fromiter((len(x) for x in nbrs), dtype=np.int64, count=n)

    # junction pixels that touch each other collapse into one node
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    junction = deg >= 3
    for i in np.nonzero(junction)[0].tolist():
        for j in nbrs[i]:
            if junction[j]:
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[rb] = ra

    node_of = -np.ones(n, dtype=np.int64)
    members: List[List[int]] = []
    root_to_node = {}
    for i in np.nonzero(deg != 2)[0].tolist():
        if deg[i] == 0:
            continue                      # isolated pixel: no road
        r = find(i) if junction[i] else i
        k = root_to_node.get(r)
        if k is None:
            k = len(members)
            root_to_node[r] = k
            members.append([])
        members[k].append(i)
        node_of[i] = k

    centre = np.stack([xs + 0.5, ys + 0.5], axis=1)
    node_xy = [centre[m].mean(axis=0) for m in members]

    edges: List[Tuple[int, int, List[int]]] = []
    started = set()
    seen = np.zeros(n, dtype=bool)

    def trace(i: int, j: int) -> None:
        path = [i, j]
        started.add((i, j))
        prev, cur = i, j
        while node_of[cur] < 0:
            a, b = nbrs[cur]
            nxt = b if a == prev else a
            path.append(nxt)
            prev, cur = cur, nxt
        started.add((cur, prev))
        seen[path] = True
        edges.append((int(node_of[i]), int(node_of[cur]), path))

    for i in np.nonzero(node_of >= 0)[0].tolist():
        for j in nbrs[i]:
            if node_of[j] == node_of[i]:
                continue                  # inside the same junction blob
            if (i, j) not in started:
                trace(i, j)

    # closed loops with no junction or end: promote one pixel to a node and walk around
    for i in np.nonzero((deg == 2) & ~seen)[0].tolist():
        if seen[i]:
            continue
        node_of[i] = len(node_xy)
        node_xy.append(centre[i])
        trace(i, nbrs[i][0])

    out = []
    for a, b, path in edges:
        pts = centre[path].copy()
        pts[0] = node_xy[a]
        pts[-1] = node_xy[b]
        out.append((a, b, pts))
    return np.array(node_xy, dtype=np.float64).reshape(-1, 2), out
