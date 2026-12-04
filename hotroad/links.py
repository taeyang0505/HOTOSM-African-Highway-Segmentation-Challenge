"""Learned gap closing ("which dead end should be linked to which road"), the connectivity idea of SAM-Road
(arXiv 2403.16051) applied on top of this project's skeleton graph instead of hand-set bridge rules.

For every dead end of the graph (after spur pruning and small-piece removal), candidate links go to the best point
of each other edge within `max_gap` px. Each candidate gets label-free features from the probability maps and the
graph; a classifier trained on out-of-fold predictions (label = the reference graph joins the two points directly)
scores them, and the best candidate per dead end above a threshold is added.

Coordinates: (x, y) in the probability window's pixels, as in hotroad.postprocess.LineGraph.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

FEATURES = ("d_m", "cos_head", "cos_target", "target_is_end", "target_deg", "same_comp", "own_comp_m", "tgt_comp_m",
            "n_mean", "n_min", "n_p10", "w_mean", "w_min", "w_p10", "leaf_n_local", "leaf_w_local", "presence",
            "rank_in_leaf", "cost_ratio", "n_leaves", "graph_m")


def _sample(prob: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    n = max(2, int(np.hypot(*(b - a)) * 2) + 1)
    t = np.linspace(0.0, 1.0, n)[:, None]
    pts = a[None] * (1 - t) + b[None] * t
    xi = np.clip(np.floor(pts[:, 0]).astype(int), 0, prob.shape[1] - 1)
    yi = np.clip(np.floor(pts[:, 1]).astype(int), 0, prob.shape[0] - 1)
    return prob[yi, xi]


def _local(prob: np.ndarray, p: np.ndarray, r: int = 8) -> float:
    x, y = int(p[0]), int(p[1])
    win = prob[max(0, y - r): y + r + 1, max(0, x - r): x + r + 1]
    return float(win.mean()) if win.size else 0.0


def candidates(graph, narrow: np.ndarray, wide: np.ndarray, mpp: float, max_gap: float, border: float,
               dir_len: float, presence: float, per_leaf: int = 6) -> List[dict]:
    """Candidate links with features. Each: leaf, e, k (index on edge e's path), xy (target point), f (feature vector)."""
    from .postprocess import _heading
    comp_of: Dict[int, int] = {}
    comp_len: Dict[int, float] = {}
    for ci, comp in enumerate(graph.components()):
        comp_len[ci] = sum(graph.length(e) for e in comp) * mpp
        for e in comp:
            comp_of[e] = ci
    graph_m = sum(comp_len.values())
    leaves = sorted(n for n in graph.inc if graph.deg(n) == 1 and not graph.near_border(graph.xy[n], border))
    out: List[dict] = []
    for leaf in leaves:
        own = graph.inc[leaf][0]
        head = _heading(graph._toward(own, leaf), dir_len)
        if head is None:
            continue
        origin = graph.xy[leaf]
        found = []
        for e, (a, b, path) in graph.edges.items():
            if e == own:
                continue
            v = path - origin
            dist = np.hypot(v[:, 0], v[:, 1])
            ok = (dist <= max_gap) & (dist > 1e-6)
            if not ok.any():
                continue
            cosang = (v @ head) / np.maximum(dist, 1e-9)
            ok &= (cosang >= -0.2) | (dist <= 1.5)
            if not ok.any():
                continue
            cost = np.where(ok, dist * (2.0 - cosang), np.inf)
            k = int(cost.argmin())
            found.append((float(cost[k]), e, k, float(dist[k]), float(cosang[k])))
        found.sort()
        for rank, (cost, e, k, dist, cosang) in enumerate(found[:per_leaf]):
            a, b, path = graph.edges[e]
            target = path[k]
            j0, j1 = max(0, k - 3), min(len(path) - 1, k + 3)
            tdir = path[j1] - path[j0]
            tn = float(np.hypot(*tdir))
            link = target - origin
            cos_t = abs(float(link @ tdir) / (tn * max(dist, 1e-9))) if tn > 1e-9 else 0.0
            end_node = a if k == 0 else b if k == len(path) - 1 else None
            sn, sw = _sample(narrow, origin, target), _sample(wide, origin, target)
            f = [dist * mpp, cosang, cos_t, float(end_node is not None), float(graph.deg(end_node)) if end_node is not None else 2.0,
                 float(comp_of.get(own) == comp_of.get(e)), comp_len.get(comp_of.get(own), 0.0), comp_len.get(comp_of.get(e), 0.0),
                 float(sn.mean()), float(sn.min()), float(np.percentile(sn, 10)), float(sw.mean()), float(sw.min()),
                 float(np.percentile(sw, 10)), _local(narrow, origin), _local(wide, origin),
                 float(presence) if presence is not None and np.isfinite(presence) else 1.0,
                 float(rank), cost / max(dist, 1e-9), float(len(leaves)), graph_m]
            out.append({"leaf": leaf, "own": own, "e": e, "k": k, "xy": target.copy(), "f": np.asarray(f, dtype=np.float32)})
    return out


IMG_FEATURES = ("i_valid", "i_link_std", "i_link_grad", "i_road_grad", "i_link_road_d", "i_link_road_p90",
                "i_road_bg_d", "i_link_bg_d", "i_link_exg", "i_road_exg", "i_link_corr", "i_road_corr",
                "i_own_tgt_d", "i_link_bright", "i_road_bright")


def _pts(a: np.ndarray, b: np.ndarray, step: float = 1.0) -> np.ndarray:
    n = max(2, int(np.hypot(*(b - a)) / step) + 1)
    t = np.linspace(0.0, 1.0, n)[:, None]
    return a[None] * (1 - t) + b[None] * t


def _at(arr: np.ndarray, pts: np.ndarray) -> np.ndarray:
    xi = np.clip(np.round(pts[:, 0]).astype(int), 0, arr.shape[1] - 1)
    yi = np.clip(np.round(pts[:, 1]).astype(int), 0, arr.shape[0] - 1)
    return arr[yi, xi]


def _normals(pts: np.ndarray) -> np.ndarray:
    d = np.gradient(pts, axis=0) if len(pts) > 1 else np.array([[1.0, 0.0]])
    d = d / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)[:, None]
    return np.stack([-d[:, 1], d[:, 0]], axis=1)


def image_features(graph, cands: Sequence[dict], img: Optional[np.ndarray], valid: Optional[np.ndarray],
                   offset: int, mpp: float) -> np.ndarray:
    """Per candidate: colour/texture along the link compared with the road it leaves and the road it joins.

    img: (S, S, 3) uint8 neighbourhood mosaic, valid: (S, S) imagery mask; graph point p sits at p + offset in it.
    Road samples = the last ~6 m of the dead end's own edge and ~±3 m of the target edge around the joining point.
    corr = colour contrast between the centre line and lines ~3 m to either side (roads are corridors)."""
    out = np.full((len(cands), len(IMG_FEATURES)), np.nan, dtype=np.float32)
    if img is None:
        return out
    from scipy import ndimage
    rgb = ndimage.gaussian_filter(img.astype(np.float32), sigma=(1.0, 1.0, 0))
    gray = rgb.mean(axis=2)
    grad = np.hypot(ndimage.sobel(gray, 0), ndimage.sobel(gray, 1))
    exg = 2 * rgb[..., 1] - rgb[..., 0] - rgb[..., 2]
    ok = valid.astype(bool)
    bg = np.median(rgb[ok], axis=0) if ok.any() else rgb.reshape(-1, 3).mean(0)
    px = 1.0 / max(mpp, 1e-6)
    side = 3.0 * px
    off = np.array([offset, offset], dtype=np.float64)

    def corr(pts):
        nrm = _normals(pts)
        c = _at(rgb, pts)
        s1, s2 = _at(rgb, pts + side * nrm), _at(rgb, pts - side * nrm)
        return float(np.mean(np.minimum(np.linalg.norm(c - s1, axis=1), np.linalg.norm(c - s2, axis=1))))

    own_cache: Dict[int, np.ndarray] = {}
    for i, c in enumerate(cands):
        leaf, e, k = c["leaf"], c["e"], c["k"]
        if leaf not in own_cache:
            path = graph._toward(c["own"], leaf)
            seg = path[-max(2, int(6 * px)):]
            own_cache[leaf] = seg + off
        own = own_cache[leaf]
        tpath = graph.edges[e][2]
        r = max(2, int(3 * px))
        tgt = tpath[max(0, k - r): k + r + 1] + off
        a, b = graph.xy[leaf] + off, c["xy"] + off
        lk = _pts(a, b)
        inner = lk[1:-1] if len(lk) > 4 else lk
        lc, oc, tc = _at(rgb, inner), _at(rgb, own), _at(rgb, tgt)
        road = np.concatenate([oc, tc])
        rmean = road.mean(0)
        dl = np.linalg.norm(lc - rmean, axis=1)
        out[i] = [float(_at(ok, lk).mean()), float(lc.std(0).mean()), float(_at(grad, inner).mean()),
                  float(np.concatenate([_at(grad, own), _at(grad, tgt)]).mean()), float(dl.mean()), float(np.percentile(dl, 90)),
                  float(np.linalg.norm(rmean - bg)), float(np.linalg.norm(lc.mean(0) - bg)),
                  float(_at(exg, inner).mean()), float(np.concatenate([_at(exg, own), _at(exg, tgt)]).mean()),
                  corr(inner) if len(inner) > 1 else np.nan, corr(own) if len(own) > 1 else np.nan,
                  float(np.linalg.norm(oc.mean(0) - tc.mean(0))), float(lc.mean()), float(road.mean())]
    return out


def apply(graph, cands: Sequence[dict], scores: np.ndarray, thr: float) -> int:
    """Add the best-scoring candidate of every dead end whose score is at least thr (highest scores first)."""
    best: Dict[int, int] = {}
    for i, c in enumerate(cands):
        if scores[i] >= thr and (c["leaf"] not in best or scores[i] > scores[best[c["leaf"]]]):
            best[c["leaf"]] = i
    made = 0
    for i in sorted(best.values(), key=lambda i: -scores[i]):
        c = cands[i]
        leaf = c["leaf"]
        if leaf not in graph.inc or graph.deg(leaf) != 1 or c["e"] not in graph.edges:
            continue
        a, b, path = graph.edges[c["e"]]
        if c["k"] >= len(path) or not np.allclose(path[c["k"]], c["xy"]):
            j = int(np.argmin(np.hypot(*(path - c["xy"]).T)))
        else:
            j = c["k"]
        own = graph.inc[leaf][0]
        end_node = a if j == 0 else b if j == len(path) - 1 else None
        if end_node is not None and end_node in (leaf, graph._other(own, leaf)):
            continue
        node = end_node if end_node is not None else graph._split(c["e"], j)
        graph._add(leaf, node, np.vstack([graph.xy[leaf], graph.xy[node]]))
        made += 1
        graph._merge(leaf)
        if node in graph.inc and graph.deg(node) == 2:
            graph._merge(node)
    return made


_MODELS: Dict[str, object] = {}


def score(cands: Sequence[dict], model_path: str) -> np.ndarray:
    if not cands:
        return np.zeros(0)
    model = _MODELS.get(model_path)
    if model is None:
        import joblib
        model = _MODELS[model_path] = joblib.load(model_path)
    X = np.stack([c["f"] for c in cands])
    return model.predict_proba(X)[:, 1]


# ---- training labels ---------------------------------------------------------------------------
def label_links(cands: Sequence[dict], graph, ref_lines: Sequence[np.ndarray], known_fn,
                near_px: float = 5.0, slack: float = 1.3, slack_px: float = 8.0) -> np.ndarray:
    """1 = the reference graph joins the dead end and the target directly (both within near_px of it, reference path no
    longer than slack x the link + slack_px), 0 = not, -1 = unknown (an end lies where there is no label).
    ref_lines: reference polylines in window coordinates; known_fn(points) -> bool array, True where labels exist."""
    from .graph import RoadGraph
    y = -np.ones(len(cands), dtype=np.int8)
    if not cands:
        return y
    ref = RoadGraph.from_lines([np.asarray(ln, dtype=np.float64) for ln in ref_lines], snap=0.5)
    pts = []
    for c in cands:
        pts += [graph.xy[c["leaf"]], c["xy"]]
    pts = np.asarray(pts)
    inside = np.asarray(known_fn(pts)).reshape(-1, 2).all(1)
    if ref.m == 0:
        y[inside] = 0
        return y
    seg, t, dist, proj = ref.project(pts)
    seg, t, dist, proj = seg.reshape(-1, 2), t.reshape(-1, 2), dist.reshape(-1, 2), proj.reshape(-1, 2, 2)
    slen = ref.seg_len
    ends = np.unique(ref.seg[seg[inside].ravel()].ravel()) if inside.any() else np.zeros(0, dtype=int)
    dmat = ref.dist_from(ends) if len(ends) else None
    row = {int(v): i for i, v in enumerate(ends)}
    for i, c in enumerate(cands):
        if not inside[i]:
            continue
        if dist[i, 0] > near_px or dist[i, 1] > near_px:
            y[i] = 0
            continue
        link = float(np.hypot(*(pts[2 * i + 1] - pts[2 * i])))
        s0, s1 = seg[i]
        a0, b0 = ref.seg[s0]
        a1, b1 = ref.seg[s1]
        if s0 == s1:
            along = abs(t[i, 0] - t[i, 1]) * slen[s0]
        else:
            opts0 = ((a0, t[i, 0] * slen[s0]), (b0, (1 - t[i, 0]) * slen[s0]))
            opts1 = ((a1, t[i, 1] * slen[s1]), (b1, (1 - t[i, 1]) * slen[s1]))
            along = min(d0 + dmat[row[int(n0)], n1] + d1 for n0, d0 in opts0 for n1, d1 in opts1)
        y[i] = int(along <= slack * link + slack_px)
    return y
