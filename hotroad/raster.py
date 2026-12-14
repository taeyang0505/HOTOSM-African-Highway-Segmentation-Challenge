"""Rasterisation of centrelines: 1-px line pixels, distance maps and band targets.

All inputs are in the corner convention (see hotroad.io). OpenCV draws with integer
coordinates at pixel centres, hence the -0.5 shift before drawing.
"""
from __future__ import annotations

from typing import List, Sequence

import cv2
import numpy as np

_SHIFT = 4                      # fractional bits handed to OpenCV (1/16 px precision)
_ONE = 1 << _SHIFT
FAR = 1e6


def _fixed_points(lines: Sequence[np.ndarray], ss: int) -> List[np.ndarray]:
    pts = []
    for ln in lines:
        ln = np.asarray(ln, dtype=np.float64)
        if ln.ndim != 2 or len(ln) < 2:
            continue
        fixed = np.round((ln[:, :2] * ss - 0.5) * _ONE).astype(np.int32)
        pts.append(fixed.reshape(-1, 1, 2))
    return pts


def draw_lines(lines: Sequence[np.ndarray], h: int, w: int, ss: int = 1, thickness: int = 1) -> np.ndarray:
    """Binary (h*ss, w*ss) uint8 canvas with the lines drawn at sub-pixel accuracy."""
    canvas = np.zeros((h * ss, w * ss), dtype=np.uint8)
    pts = _fixed_points(lines, ss)
    if pts:
        cv2.polylines(canvas, pts, False, 1, thickness, cv2.LINE_8, _SHIFT)
    return canvas


def line_pixels(lines: Sequence[np.ndarray], h: int, w: int) -> np.ndarray:
    """Centres (x, y) of the pixels a 1-px rasterisation of the lines touches."""
    ys, xs = np.nonzero(draw_lines(lines, h, w))
    return np.stack([xs + 0.5, ys + 0.5], axis=1).astype(np.float64)


def _distance_ss(lines, h, w, ss):
    canvas = draw_lines(lines, h, w, ss)
    if not canvas.any():
        return None
    return cv2.distanceTransform(1 - canvas, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def distance_map(lines: Sequence[np.ndarray], h: int, w: int, ss: int = 4) -> np.ndarray:
    """Distance (native px) from every pixel to the nearest line; FAR where there is none."""
    d = _distance_ss(lines, h, w, ss)
    if d is None:
        return np.full((h, w), FAR, dtype=np.float32)
    if ss > 1:
        d = d.reshape(h, ss, w, ss).mean(axis=(1, 3))
    return (d / ss).astype(np.float32)


def band_targets(lines: Sequence[np.ndarray], h: int, w: int, half_widths_px: Sequence[float],
                 ss: int = 4) -> np.ndarray:
    """(C, h, w) float32 area coverage of bands of the given half-widths around the lines.

    Each band is drawn as an anti-aliased thick line at ss-times resolution and
    box-averaged, which keeps the centreline position to about 0.04 px (measured) -
    it matters because the scoring tolerance is only 1 m, i.e. 2-3 px.
    """
    out = np.zeros((len(half_widths_px), h, w), dtype=np.float32)
    pts = _fixed_points(lines, ss)
    if not pts:
        return out
    for c, hw in enumerate(half_widths_px):
        canvas = np.zeros((h * ss, w * ss), dtype=np.uint8)
        # OpenCV rounds odd thicknesses up and anti-aliasing adds about 1.4 px of fringe
        # (both measured), so pick the even thickness that lands closest to the wanted width
        thick = max(2, 2 * int(round((2.0 * hw * ss - 1.4) / 2.0)))
        cv2.polylines(canvas, pts, False, 255, thick, cv2.LINE_AA, _SHIFT)
        if ss > 1:
            canvas = cv2.resize(canvas, (w, h), interpolation=cv2.INTER_AREA)
        out[c] = canvas.astype(np.float32) / 255.0
    return out


def half_width_px(spec: dict, mpp: float) -> float:
    """Half-width in pixels for a target channel spec.

    spec: {"w_m": 3.0} (total width in metres) or {"w_px": 5} (total width in pixels),
    optionally with "min_px" / "max_px" clamps on the total width.
    """
    if "w_px" in spec:
        width = float(spec["w_px"])
    else:
        width = float(spec["w_m"]) / max(float(mpp), 1e-6)
    width = min(max(width, float(spec.get("min_px", 2.0))), float(spec.get("max_px", 1e9)))
    return 0.5 * width


def half_widths_px(specs: Sequence[dict], mpp: float) -> List[float]:
    return [half_width_px(s, mpp) for s in specs]


# ----------------------------------------------------------------------------
# junctions
# ----------------------------------------------------------------------------
_RING8 = ((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))        # clockwise from the north-west


def junction_points(lines: Sequence[np.ndarray], h: int, w: int) -> np.ndarray:
    """(N, 2) x, y of the places where three or more branches of the line raster meet.

    Found the way the leaderboard scorer finds its graph nodes (hotroad/scorer_raster.py): on the 1-px raster, a pixel
    whose ring of eight neighbours changes from empty to line three times or more; touching pixels count as one
    junction (their centre), plus the 3-way nodes the scorer's line walk creates where that rule finds nothing (acute
    merges, crossings; see below). TOPO starts a walk at each of them, so a prediction needs a node there."""
    mask = draw_lines(lines, h, w) > 0
    if not mask.any():
        return np.zeros((0, 2), dtype=np.float64)
    pad = np.zeros((h + 2, w + 2), dtype=bool)
    pad[1:-1, 1:-1] = mask
    ring = [pad[1 + dr:h + 1 + dr, 1 + dc:w + 1 + dc] for dr, dc in _RING8]
    cross = np.zeros((h, w), dtype=np.int16)
    for k in range(8):
        cross += (~ring[k]) & ring[(k + 1) % 8]
    count, lab, _, centres = cv2.connectedComponentsWithStats((mask & (cross >= 3)).astype(np.uint8), connectivity=8)
    pts = centres[1:count].astype(np.float64) + 0.5
    # (2026-12-04, external review) the scorer also creates nodes where its walk along the 1-px line gets stuck: at acute
    # Y merges and at crossings, where the ring rule above finds nothing (a 15-degree Y: 27 % found by the rule, 70 % of
    # them carry a 3-way node in the scorer's graph). Add the scorer's own nodes of degree >= 3 that the rule missed.
    from .scorer_raster import draw_mask, mask_to_graph
    g = mask_to_graph(draw_mask(lines, h, w) > 0, 1.0)
    if len(g.xy):
        deg = np.zeros(len(g.xy), dtype=np.int64)
        for a, b, _ in g.edges:
            deg[a] += 1
            deg[b] += 1
        extra = np.asarray(g.xy, dtype=np.float64)[deg >= 3] + 0.5
        if len(pts) and len(extra):
            far = np.min(np.hypot(extra[:, None, 0] - pts[None, :, 0], extra[:, None, 1] - pts[None, :, 1]), axis=1) > 3.0
            extra = extra[far]
        if len(extra):
            pts = np.vstack([pts, extra]) if len(pts) else extra
    return pts


def junction_target(lines: Sequence[np.ndarray], h: int, w: int, radius_px: float, ss: int = 4) -> np.ndarray:
    """(h, w) float32 area coverage of discs of the given radius around the junctions of the lines."""
    pts = junction_points(lines, h, w)
    if not len(pts):
        return np.zeros((h, w), dtype=np.float32)
    canvas = np.zeros((h * ss, w * ss), dtype=np.uint8)
    radius = max(1, int(round(radius_px * ss * _ONE)))
    for x, y in pts:
        centre = (int(round((x * ss - 0.5) * _ONE)), int(round((y * ss - 0.5) * _ONE)))
        cv2.circle(canvas, centre, radius, 255, -1, cv2.LINE_AA, _SHIFT)
    if ss > 1:
        canvas = cv2.resize(canvas, (w, h), interpolation=cv2.INTER_AREA)
    return canvas.astype(np.float32) / 255.0


# ----------------------------------------------------------------------------
# orientation (auxiliary target, Batra et al., "Improved Road Connectivity by Joint Learning of Orientation and
# Segmentation", CVPR 2019)
# ----------------------------------------------------------------------------
def orientation_target(lines: Sequence[np.ndarray], h: int, w: int, half_width_px: float, bins: int) -> np.ndarray:
    """(h, w) int64 orientation class of the nearest road segment, -1 away from roads.

    Roads are undirected, so the angle is folded into [0, 180) degrees and cut into `bins` classes. Every segment
    is drawn as a thick line carrying its own class; where two roads overlap (junctions) the later one wins, which
    only blurs a few pixels at crossings."""
    canvas = np.zeros((h, w), dtype=np.int32)                      # 0 = no road, k + 1 = class k
    thick = max(1, int(round(2.0 * half_width_px)))
    for ln in lines:
        ln = np.asarray(ln, dtype=np.float64)
        if ln.ndim != 2 or len(ln) < 2:
            continue
        for a, b in zip(ln[:-1], ln[1:]):
            dx, dy = b[0] - a[0], b[1] - a[1]
            if dx * dx + dy * dy < 1e-6:
                continue
            ang = np.degrees(np.arctan2(dy, dx)) % 180.0
            k = int(ang / (180.0 / bins)) % bins
            pa = tuple(int(v) for v in np.round((a - 0.5) * _ONE))
            pb = tuple(int(v) for v in np.round((b - 0.5) * _ONE))
            cv2.line(canvas, pa, pb, int(k + 1), thick, cv2.LINE_8, _SHIFT)
    return canvas.astype(np.int64) - 1
