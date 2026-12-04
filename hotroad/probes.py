"""Deliberate edits of a prediction whose leaderboard effect differs between scorer hypotheses.

The live scorer is not published. Submitting a prediction and an edited copy of it, and
comparing the leaderboard difference with the difference each local scorer predicts on
validation tiles, shows which local scorer behaves like the leaderboard.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from shapely.geometry import LineString, box


def add_stubs(lines: Sequence[np.ndarray], mpp: float, every_m: float = 10.0, length_m: float = 1.5,
              size: Tuple[int, int] = (256, 256)) -> List[np.ndarray]:
    """Add a short perpendicular twig every `every_m` metres of road.

    A scorer that removes spurs shorter than 2 m before scoring (the vector scorer) gives
    exactly the same score; a raster scorer sees extra junction and end nodes."""
    h, w = size
    out: List[np.ndarray] = []
    step, length = every_m / mpp, length_m / mpp
    for ln in lines:
        ln = np.asarray(ln, dtype=np.float64)
        seg = np.hypot(*np.diff(ln, axis=0).T)
        cum = np.r_[0.0, np.cumsum(seg)]
        main = [ln[0]]
        twigs = []
        positions = np.arange(step / 2, cum[-1], step)
        k = 0
        for i in range(len(seg)):
            while k < len(positions) and positions[k] <= cum[i + 1]:
                if seg[i] > 1e-9:
                    t = (positions[k] - cum[i]) / seg[i]
                    p = ln[i] + t * (ln[i + 1] - ln[i])
                    tangent = (ln[i + 1] - ln[i]) / seg[i]
                    normal = np.array([-tangent[1], tangent[0]])
                    q = p + normal * length
                    if not (0 <= q[0] <= w and 0 <= q[1] <= h):
                        q = p - normal * length
                    if 0 <= q[0] <= w and 0 <= q[1] <= h:
                        main.append(p)
                        twigs.append(np.array([p, q]))
                k += 1
            main.append(ln[i + 1])
        out.append(np.array(main))
        out.extend(twigs)
    return out


def duplicate_parallel(lines: Sequence[np.ndarray], mpp: float, offset_m: float = 0.5,
                       size: Tuple[int, int] = (256, 256)) -> List[np.ndarray]:
    """Draw every road twice, `offset_m` apart. A one-to-one matching scorer loses about
    half its precision; a scorer that only asks "is this pixel within 1 m" does not."""
    h, w = size
    frame = box(0, 0, w, h)
    out = [np.asarray(ln, dtype=np.float64) for ln in lines]
    for ln in lines:
        try:
            shifted = LineString(ln).offset_curve(offset_m / mpp).intersection(frame)
        except Exception:
            continue
        for part in getattr(shifted, "geoms", [shifted]):
            if part.geom_type == "LineString" and part.length > 1.0:
                out.append(np.asarray(part.coords, dtype=np.float64))
    return out


def shift_all(lines: Sequence[np.ndarray], dx_px: float, dy_px: float, size: Tuple[int, int] = (256, 256)) -> List[np.ndarray]:
    h, w = size
    return [np.clip(np.asarray(ln, dtype=np.float64) + (dx_px, dy_px), [0, 0], [w, h]) for ln in lines]


PROBES = {
    "stubs_1.5m_every_5m": lambda lines, mpp: add_stubs(lines, mpp, 5.0, 1.5),
    "parallel_copy_0.5m": lambda lines, mpp: duplicate_parallel(lines, mpp, 0.5),
    "shift_half_pixel": lambda lines, mpp: shift_all(lines, 0.5, 0.5),
}


def apply_probe(name: str, lines_by_tile: Dict[str, List[np.ndarray]], mpps: Dict[str, float]) -> Dict[str, List[np.ndarray]]:
    fn = PROBES[name]
    return {tile: (fn(lines, mpps[tile]) if lines else []) for tile, lines in lines_by_tile.items()}
