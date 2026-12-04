"""Local approximation of the leaderboard score.

score = 0.5 * buffered centreline F1 (micro) + 0.3 * APLS + 0.2 * TOPO F1

The organisers have not published the scorer parameters, so everything that is a
guess lives in ScoreCfg and can be changed in one place. Treat the absolute value as
a proxy; use it to rank variants and calibrate against the public leaderboard.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import shapely
from scipy.optimize import linear_sum_assignment

from .graph import RoadGraph
from .par import worker_pool
from .raster import line_pixels
from .scorer_raster import score_tile_raster
from .scorer_vector import score_tile_vector

Lines = Sequence[np.ndarray]


@dataclass
class ScoreCfg:
    # "lb":     the raster scorer with every tile taken as 0.25 m per pixel, which is how the leaderboard behaves
    #           (line F1, APLS and TOPO of the first submission all within 0.011) - use this for tuning.
    # "lb4px":  the first calibration: true pixel size, line-F1 tolerance 4 px (TOPO comes out 0.05 too low).
    # "raster": reimplementation of the organiser-side raster scorer (docs/SCORER_NOTES.md section 1), the default.
    # "vector": reimplementation of the organiser-side vector scorer (section 2); the leaderboard is NOT this one.
    # "approx": this project's first geometric approximation, kept only for its unit tests.
    profile: str = "raster"
    r_tol_px: float = 0.0             # > 0: line-F1 tolerance in pixels instead of tol_m (set by the "lb4px" profile)
    r_fixed_mpp: float = 0.0          # "lb" profile: metres per pixel assumed for every tile (0 = 0.25)
    # --- buffered centreline F1 -------------------------------------------
    tol_m: float = 1.0                # stated on the competition page
    # --- raster profile constants (as published in the organiser's repository) ---
    r_frag_m: float = 5.0             # pieces whose graph is shorter than this are erased first
    r_snap_m: float = 4.0
    r_mid_m: float = 10.0
    r_min_path_m: float = 10.0
    r_radius_m: float = 60.0
    r_interval_m: float = 10.0
    r_hole_m: float = 4.0
    r_margin_m: float = 0.0           # organiser's `border_margin_m`: strip cut off all four sides of both masks before scoring
    # --- vector profile: APLS (SpaceNet-style defaults) and TOPO ----------
    apls_spacing_m: float = 50.0      # control point every N metres along an edge
    apls_snap_m: float = 4.0          # control points farther than this from the other graph are "missing"
    apls_min_path_m: float = 10.0     # ignore control-point pairs closer than this along the graph
    apls_empty_ref: str = "zero"      # reference empty, prediction not: "zero" or "skip"
    # --- TOPO --------------------------------------------------------------
    topo_seed_m: float = 25.0         # a start point every N metres of reference road
    topo_seed_snap_m: float = 5.0     # start point must have a prediction within this distance
    topo_radius_m: float = 100.0      # how far the walk goes along each graph
    topo_step_m: float = 2.5          # marble / hole spacing
    topo_tol_m: float = 2.5           # marble-to-hole matching distance
    # --- misc --------------------------------------------------------------
    snap_px: float = 1e-3             # vertices closer than this are the same junction
    weights: Tuple[float, float, float] = (0.5, 0.3, 0.2)


# ----------------------------------------------------------------------------
# buffered centreline F1
# ----------------------------------------------------------------------------
def _multiline(lines: Lines):
    return shapely.multilinestrings([shapely.linestrings(np.asarray(ln, dtype=np.float64)) for ln in lines])


def centreline_counts(pred: Lines, ref: Lines, h: int, w: int, mpp: float, tol_m: float = 1.0):
    """(pred px within tol of ref, pred px, ref px within tol of pred, ref px)."""
    tol_px = tol_m / mpp + 1e-9
    pp = line_pixels(pred, h, w) if len(pred) else np.zeros((0, 2))
    rp = line_pixels(ref, h, w) if len(ref) else np.zeros((0, 2))
    hit_p = hit_r = 0
    if len(pp) and len(rp):
        hit_p = int((shapely.distance(shapely.points(pp), _multiline(ref)) <= tol_px).sum())
        hit_r = int((shapely.distance(shapely.points(rp), _multiline(pred)) <= tol_px).sum())
    return hit_p, len(pp), hit_r, len(rp)


# ----------------------------------------------------------------------------
# APLS
# ----------------------------------------------------------------------------
def _apls_one_way(src: RoadGraph, dst: RoadGraph, spacing: float, snap: float, min_path: float) -> Optional[float]:
    deg = src.degree()
    nodes = np.nonzero((deg != 2) & (deg > 0))[0]
    s_seg, s_t, _ = src.sample(spacing)
    src2, mids = src.insert(s_seg, s_t)
    ctrl = np.unique(np.r_[nodes, mids]).astype(np.int64)
    if len(ctrl) < 2:
        return None
    paths = src2.dist_from(ctrl)[:, ctrl]
    iu, ju = np.triu_indices(len(ctrl), 1)
    ls = paths[iu, ju]
    ok = np.isfinite(ls) & (ls > max(min_path, 1e-9))
    if not ok.any():
        return None
    iu, ju, ls = iu[ok], ju[ok], ls[ok]
    if dst.m == 0:
        return 0.0
    seg_i, t, dist, _ = dst.project(src2.xy[ctrl])
    hit = dist <= snap
    ld = np.full(len(ls), np.inf)
    if hit.any():
        dst2, vid = dst.insert(seg_i[hit], t[hit])
        dd = dst2.dist_from(vid)[:, vid]
        pos = -np.ones(len(ctrl), dtype=np.int64)
        pos[np.nonzero(hit)[0]] = np.arange(int(hit.sum()))
        both = (pos[iu] >= 0) & (pos[ju] >= 0)
        ld[both] = dd[pos[iu[both]], pos[ju[both]]]
    diff = np.ones(len(ls))
    fin = np.isfinite(ld)
    diff[fin] = np.minimum(1.0, np.abs(ls[fin] - ld[fin]) / ls[fin])
    return float(1.0 - diff.mean())


def apls_tile(ref: RoadGraph, pred: RoadGraph, cfg: ScoreCfg) -> Optional[float]:
    """Symmetric APLS for one tile, or None when it cannot be calculated."""
    if ref.m == 0:
        if pred.m == 0:
            return None
        return 0.0 if cfg.apls_empty_ref == "zero" else None
    a = _apls_one_way(ref, pred, cfg.apls_spacing_m, cfg.apls_snap_m, cfg.apls_min_path_m)
    if a is None:
        return None
    if pred.m == 0:
        return 0.0
    b = _apls_one_way(pred, ref, cfg.apls_spacing_m, cfg.apls_snap_m, cfg.apls_min_path_m)
    if b is None:
        return a
    if a <= 0 or b <= 0:
        return 0.0
    return 2 * a * b / (a + b)


# ----------------------------------------------------------------------------
# TOPO
# ----------------------------------------------------------------------------
def _match(a: np.ndarray, b: np.ndarray, tol: float) -> int:
    d = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
    ok = d <= tol
    if not ok.any():
        return 0
    rows, cols = linear_sum_assignment(np.where(ok, d, 1e6))
    return int(ok[rows, cols].sum())


def topo_counts(ref: RoadGraph, pred: RoadGraph, cfg: ScoreCfg) -> Tuple[int, int, int]:
    """(matched, predicted points, reference points) summed over all start points of a tile."""
    if ref.m == 0:
        return 0, 0, 0
    step, radius = cfg.topo_step_m, cfg.topo_radius_m
    m_seg, m_t, m_xy = ref.sample(step, offset=step / 2, min_one=True)
    s_seg, s_t, s_xy = ref.sample(cfg.topo_seed_m, offset=cfg.topo_seed_m / 2, min_one=True)
    ns = len(s_seg)
    ref2, ids = ref.insert(np.r_[s_seg, m_seg], np.r_[s_t, m_t])
    reach_ref = ref2.dist_from(ids[:ns])[:, ids[ns:]] <= radius
    n_ref = int(reach_ref.sum())
    if pred.m == 0:
        return 0, 0, n_ref
    h_seg, h_t, h_xy = pred.sample(step, offset=step / 2, min_one=True)
    p_seg, p_t, p_dist, _ = pred.project(s_xy)
    hit = p_dist <= cfg.topo_seed_snap_m
    if not hit.any():
        return 0, 0, n_ref
    nh = int(hit.sum())
    pred2, pids = pred.insert(np.r_[p_seg[hit], h_seg], np.r_[p_t[hit], h_t])
    reach_pred = pred2.dist_from(pids[:nh])[:, pids[nh:]] <= radius
    matched = n_pred = 0
    for row, seed in enumerate(np.nonzero(hit)[0]):
        marbles = m_xy[reach_ref[seed]]
        holes = h_xy[reach_pred[row]]
        n_pred += len(holes)
        if len(marbles) and len(holes):
            matched += _match(marbles, holes, cfg.topo_tol_m)
    return matched, n_pred, n_ref


# ----------------------------------------------------------------------------
# dataset level
# ----------------------------------------------------------------------------
def score_tile(pred: Lines, ref: Lines, mpp: float, hw: Tuple[int, int], cfg: ScoreCfg) -> dict:
    if cfg.profile == "raster":
        return score_tile_raster(pred, ref, mpp, hw, cfg)
    if cfg.profile == "lb":
        # leaderboard calibration, second version (docs/LB_CALIBRATION.md): the live scorer behaves as if every tile
        # were 0.25 m per pixel - 1 m is 4 px everywhere and the APLS / TOPO distances stretch with it
        # third version (two submissions): line F1 and TOPO match the fixed pixel size, APLS matches the true one
        # (APLS with 0.25 came out 0.011 and 0.016 above the leaderboard, with the true size 0.002 below and 0.003 above)
        fixed = cfg.r_fixed_mpp if cfg.r_fixed_mpp > 0 else 0.25
        return score_tile_raster(pred, ref, fixed, hw, cfg, mpp_apls=mpp)
    if cfg.profile == "lb025":
        fixed = cfg.r_fixed_mpp if cfg.r_fixed_mpp > 0 else 0.25
        return score_tile_raster(pred, ref, fixed, hw, cfg)
    if cfg.profile == "lb4px":
        # first calibration: true metres per pixel, line-F1 tolerance of 4 px (matches F1 and APLS, TOPO 0.05 too low)
        return score_tile_raster(pred, ref, mpp, hw, cfg if cfg.r_tol_px > 0 else replace(cfg, r_tol_px=4.0))
    if cfg.profile == "vector":
        return score_tile_vector(pred, ref, mpp, hw, cfg)
    if cfg.profile != "approx":
        raise ValueError(f"unknown scorer profile {cfg.profile!r}")
    h, w = hw
    hit_p, n_p, hit_r, n_r = centreline_counts(pred, ref, h, w, mpp, cfg.tol_m)
    g_ref = RoadGraph.from_lines(ref, scale=mpp, snap=cfg.snap_px)
    g_pred = RoadGraph.from_lines(pred, scale=mpp, snap=cfg.snap_px)
    apls = apls_tile(g_ref, g_pred, cfg)
    t_hit, t_pred, t_ref = topo_counts(g_ref, g_pred, cfg)
    return {"hit_p": hit_p, "n_p": n_p, "hit_r": hit_r, "n_r": n_r, "apls": apls,
            "t_hit": t_hit, "t_pred": t_pred, "t_ref": t_ref}


def _score_job(args):
    key, pred, ref, mpp, hw, cfg = args
    return key, score_tile(pred, ref, mpp, hw, cfg)


def _f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r > 0 else 0.0


def aggregate(tiles: Iterable[dict], cfg: ScoreCfg, weights: Optional[Sequence[float]] = None) -> dict:
    """Pool per-tile results into the three metrics and the final score.

    `weights` (one per tile) re-weights tiles, e.g. to the test set's city mix: counts
    are multiplied by the weight and APLS becomes a weighted mean."""
    tiles = list(tiles)
    w = np.ones(len(tiles)) if weights is None else np.asarray(weights, dtype=np.float64)

    def total(key: str) -> float:
        return float(sum(wi * t[key] for wi, t in zip(w, tiles)))

    hit_p, n_p, hit_r, n_r = total("hit_p"), total("n_p"), total("hit_r"), total("n_r")
    precision = hit_p / n_p if n_p else 0.0
    recall = hit_r / n_r if n_r else 0.0
    f1 = _f1(precision, recall)
    scored = [(wi, t["apls"]) for wi, t in zip(w, tiles) if t["apls"] is not None]
    wsum = sum(wi for wi, _ in scored)
    apls = float(sum(wi * a for wi, a in scored) / wsum) if wsum > 0 else 0.0
    # the vector scorer matches in both directions, so precision and recall have their own numerators
    t_hit_p = float(sum(wi * t.get("t_hit_p", t["t_hit"]) for wi, t in zip(w, tiles)))
    t_hit_r = float(sum(wi * t.get("t_hit_r", t["t_hit"]) for wi, t in zip(w, tiles)))
    t_pred, t_ref = total("t_pred"), total("t_ref")
    topo_p = t_hit_p / t_pred if t_pred else 0.0
    topo_r = t_hit_r / t_ref if t_ref else 0.0
    topo = _f1(topo_p, topo_r)
    mix = cfg.weights
    return {"score": mix[0] * f1 + mix[1] * apls + mix[2] * topo,
            "f1": f1, "precision": precision, "recall": recall,
            "apls": apls, "apls_tiles": len(scored),
            "topo": topo, "topo_p": topo_p, "topo_r": topo_r, "tiles": len(tiles)}


def score_dataset(preds: Dict[str, Lines], refs: Dict[str, Lines], mpps: Dict[str, float],
                  size: Tuple[int, int] = (256, 256), sizes: Optional[Dict[str, Tuple[int, int]]] = None,
                  cfg: Optional[ScoreCfg] = None, workers: int = 0, return_tiles: bool = False):
    """Score predictions against references. Keys are tile IDs; a missing prediction counts as empty."""
    cfg = cfg or ScoreCfg()
    jobs = [(k, preds.get(k, []), refs[k], float(mpps[k]), (sizes or {}).get(k, size), cfg) for k in refs]
    if workers and len(jobs) > 64:
        with worker_pool(workers) as pool:
            done = pool.map(_score_job, jobs, chunksize=16)
    else:
        done = [_score_job(j) for j in jobs]
    per_tile = dict(done)
    out = aggregate(per_tile.values(), cfg)
    return (out, per_tile) if return_tiles else out
