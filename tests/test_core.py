"""Unit tests for the data-independent core: WKT I/O, rasteriser, graph, scorer, post-processing."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from hotroad.graph import RoadGraph  # noqa: E402
from hotroad.io import (EMPTY_WKT, lines_to_wkt, parse_lines, read_rows, validate_submission,  # noqa: E402
                        write_submission)
from hotroad.metrics import ScoreCfg, score_dataset, score_tile  # noqa: E402
from hotroad.postprocess import PostCfg, prob_to_lines  # noqa: E402
from hotroad.raster import band_targets, distance_map, line_pixels  # noqa: E402

HW = (256, 256)
CROSS = [np.array([[0.0, 100.0], [128.0, 100.0], [256.0, 100.0]]),      # horizontal road with a junction vertex
         np.array([[128.0, 100.0], [128.0, 256.0]])]                    # branch going down from it


def shifted(lines, dx=0.0, dy=0.0):
    return [ln + np.array([dx, dy]) for ln in lines]


# ---------------------------------------------------------------- io
def test_wkt_roundtrip_and_empty():
    wkt = lines_to_wkt(CROSS)
    assert wkt == "MULTILINESTRING ((0 100, 128 100, 256 100), (128 100, 128 256))"
    back = parse_lines(wkt)
    assert len(back) == 2 and np.allclose(back[0], CROSS[0])
    assert lines_to_wkt([]) == EMPTY_WKT
    assert parse_lines(EMPTY_WKT) == [] and parse_lines("") == [] and parse_lines(None) == []
    assert lines_to_wkt([np.array([[5.0, 5.0], [5.0, 5.0]])]) == EMPTY_WKT          # zero-length line is dropped
    assert lines_to_wkt([np.array([[1.004, 2.0], [3.5, 4.126]])]) == "MULTILINESTRING ((1 2, 3.5 4.13))"


def test_centre_origin_is_half_a_pixel():
    wkt = "MULTILINESTRING ((10 20, 30 20))"
    assert np.allclose(parse_lines(wkt, origin="center")[0], [[10.5, 20.5], [30.5, 20.5]])
    assert lines_to_wkt(parse_lines(wkt, origin="center"), origin="center") == wkt


def test_submission_validation(tmp_path):
    ids = ["ID_1", "ID_2"]
    sample = tmp_path / "sample.csv"
    write_submission(sample, ids, [EMPTY_WKT, EMPTY_WKT])
    good = tmp_path / "good.csv"
    write_submission(good, ids, [lines_to_wkt(CROSS), EMPTY_WKT])
    stats = validate_submission(good, sample)
    assert stats["rows"] == 2 and stats["non_empty"] == 1 and stats["total_vertices"] == 5
    assert [r["metres_per_pixel"] for r in read_rows(good)] == ["", ""]
    bad = tmp_path / "bad.csv"
    write_submission(bad, ids, ["MULTILINESTRING ((0 0, 300 10))", EMPTY_WKT])
    with pytest.raises(ValueError):
        validate_submission(bad, sample)
    write_submission(bad, ids[::-1], [EMPTY_WKT, EMPTY_WKT])
    with pytest.raises(ValueError):
        validate_submission(bad, sample)
    write_submission(bad, ids, ["LINESTRING (0 0, 3 1)", EMPTY_WKT])
    with pytest.raises(ValueError):
        validate_submission(bad, sample)


# ---------------------------------------------------------------- raster
def test_band_is_centred_on_the_line():
    line = [np.array([[100.0, 0.0], [100.0, 256.0]])]           # runs along the boundary of columns 99 | 100
    band = band_targets(line, 256, 256, [2.0])[0]
    row = band[128]
    assert abs(row.sum() - 4.0) < 0.3                           # 2 px either side
    centroid = (row * (np.arange(256) + 0.5)).sum() / row.sum()
    assert abs(centroid - 100.0) < 0.05
    half = [np.array([[100.5, 0.0], [100.5, 256.0]])]           # through the centre of column 100
    row = band_targets(half, 256, 256, [2.0])[0][128]
    assert abs((row * (np.arange(256) + 0.5)).sum() / row.sum() - 100.5) < 0.05


def test_distance_map_and_line_pixels():
    line = [np.array([[0.0, 50.5], [256.0, 50.5]])]
    d = distance_map(line, 256, 256)
    assert d[50, 10] < 0.3 and abs(d[60, 10] - 10.0) < 0.3
    px = line_pixels(line, 256, 256)
    assert len(px) == 256 and np.allclose(px[:, 1], 50.5)
    assert distance_map([], 8, 8).min() > 1e5 and band_targets([], 8, 8, [1.0]).sum() == 0


# ---------------------------------------------------------------- graph
def test_graph_merges_shared_vertices():
    g = RoadGraph.from_lines(CROSS)
    assert g.n == 4 and g.m == 3
    assert sorted(g.degree().tolist()) == [1, 1, 1, 3]
    assert abs(g.length - (256 + 156)) < 1e-9
    assert len(g.chains()) == 3
    d = g.dist_from([0])[0]
    far = int(np.argmax(g.xy[:, 1]))
    assert abs(d[far] - (128 + 156)) < 1e-9


def test_graph_project_insert_sample():
    g = RoadGraph.from_lines([np.array([[0.0, 0.0], [10.0, 0.0]])])
    seg, t, dist, proj = g.project(np.array([[4.0, 3.0], [20.0, 0.0]]))
    assert np.allclose(t, [0.4, 1.0]) and np.allclose(dist, [3.0, 10.0]) and np.allclose(proj[0], [4.0, 0.0])
    g2, ids = g.insert(seg, t)
    assert g2.n == 3 and g2.m == 2 and ids[1] == 1               # t == 1 reuses the end vertex
    assert abs(g2.dist_from([ids[0]])[0][1] - 6.0) < 1e-9
    _, _, pts = g.sample(4.0)
    assert np.allclose(pts[:, 0], [4.0, 8.0])
    _, _, pts = g.sample(50.0, min_one=True)
    assert np.allclose(pts, [[5.0, 0.0]])
    ring = RoadGraph.from_lines([np.array([[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]], dtype=float)])
    assert len(ring.chains()) == 1 and abs(ring.length - 40) < 1e-9


# ---------------------------------------------------------------- metrics
VEC = ScoreCfg(profile="approx")


def one(pred, ref, mpp=0.5, cfg=None):
    return score_dataset({"a": pred}, {"a": ref}, {"a": mpp}, cfg=cfg or VEC)


def test_perfect_prediction_scores_one():
    s = one(CROSS, CROSS)
    assert s["f1"] == 1.0 and s["apls"] == 1.0 and s["topo"] == 1.0 and abs(s["score"] - 1.0) < 1e-9


def test_tolerance_is_one_metre():
    inside = one(shifted(CROSS, dy=1.5), [CROSS[0]] + [CROSS[1]], mpp=0.5)       # 0.75 m off
    assert inside["f1"] > 0.9
    outside = one(shifted([CROSS[0]], dy=5.0), [CROSS[0]], mpp=0.5)             # 2.5 m off
    assert outside["f1"] == 0.0
    assert outside["apls"] == 1.0                                              # still within the 4 m snap


def test_gap_costs_connectivity_more_than_pixels():
    broken = [np.array([[0.0, 100.0], [110.0, 100.0]]), np.array([[146.0, 100.0], [256.0, 100.0]]), CROSS[1]]
    s = one(broken, CROSS)
    assert s["precision"] > 0.99 and 0.85 < s["recall"] < 0.95
    assert s["apls"] < 0.6 and s["topo"] < 0.9
    assert s["score"] < one(CROSS, CROSS)["score"] - 0.15


def test_false_branch_costs_precision_and_apls():
    extra = CROSS + [np.array([[60.0, 100.0], [60.0, 0.0]])]
    s = one(extra, CROSS)
    assert s["recall"] > 0.99 and s["precision"] < 0.85 and s["apls"] < 1.0


def test_empty_cases():
    cfg = VEC
    assert score_tile([], [], 0.5, HW, cfg)["apls"] is None                     # nothing to compare: tile skipped
    assert score_tile(CROSS, [], 0.5, HW, cfg)["apls"] == 0.0
    assert score_tile(CROSS, [], 0.5, HW, ScoreCfg(profile="approx", apls_empty_ref="skip"))["apls"] is None
    missed = one([], CROSS)
    assert missed["score"] == 0.0 and missed["recall"] == 0.0
    both = score_dataset({"a": [], "b": CROSS}, {"a": [], "b": CROSS}, {"a": 0.5, "b": 0.5}, cfg=VEC)
    assert both["score"] == 1.0 and both["apls_tiles"] == 1


def test_micro_pooling_weights_tiles_by_length():
    long_ref = [np.array([[0.0, 100.0], [256.0, 100.0]])]
    short_ref = [np.array([[0.0, 50.0], [20.0, 50.0]])]
    s = score_dataset({"a": long_ref, "b": []}, {"a": long_ref, "b": short_ref}, {"a": 0.5, "b": 0.5}, cfg=VEC)
    assert s["precision"] == 1.0 and abs(s["recall"] - 256 / 276) < 0.01


# ---------------------------------------------------------------- post-processing
def roundtrip(lines, mpp=0.5, half_width=2.5, cfg=None):
    prob = band_targets(lines, 256, 256, [half_width])
    return prob_to_lines(prob, mpp, cfg or PostCfg())


def test_roundtrip_of_a_junction():
    pred = roundtrip(CROSS)
    s = one(pred, CROSS)
    assert s["f1"] > 0.97 and s["apls"] > 0.97 and s["topo"] > 0.97, s
    g = RoadGraph.from_lines(pred)
    assert sorted(g.degree()[g.degree() != 2].tolist()) == [1, 1, 1, 3]          # one T-junction, three ends
    ends = g.xy[g.degree() == 1]
    assert np.all((np.abs(ends[:, 0]) < 1e-6) | (np.abs(ends[:, 0] - 256) < 1e-6) | (np.abs(ends[:, 1] - 256) < 1e-6))


def test_roundtrip_keeps_subpixel_position():
    line = [np.array([[0.0, 77.3], [256.0, 130.6]])]
    pred = roundtrip(line)
    assert len(pred) == 1
    from shapely.geometry import LineString
    truth, got = LineString(line[0]), LineString(pred[0])
    worst = max(truth.distance(got.interpolate(t, normalized=True)) for t in np.linspace(0.1, 0.9, 30))
    assert worst < 0.35, worst                                                  # well inside the 1 m (2 px) tolerance
    assert len(pred[0]) <= 6                                                    # a straight road needs few vertices


def test_bridge_closes_small_gaps_only():
    broken = [np.array([[0.0, 100.0], [120.0, 100.0]]), np.array([[130.0, 100.0], [256.0, 100.0]])]
    prob = band_targets(broken, 256, 256, [2.5])
    assert prob[0, 100, 125] == 0                                              # there really is a hole
    joined = prob_to_lines(prob, 0.5, PostCfg(bridge_m=6.0, bridge_prob=0.0))
    assert RoadGraph.from_lines(joined).degree().tolist().count(1) == 2          # one continuous road
    assert one(joined, [CROSS[0]])["apls"] > 0.97
    apart = prob_to_lines(prob, 0.5, PostCfg(bridge_m=0.0))
    assert RoadGraph.from_lines(apart).degree().tolist().count(1) == 4
    wide = [np.array([[0.0, 100.0], [100.0, 100.0]]), np.array([[160.0, 100.0], [256.0, 100.0]])]
    kept = prob_to_lines(band_targets(wide, 256, 256, [2.5]), 0.5, PostCfg(bridge_m=6.0, bridge_prob=0.0))
    assert RoadGraph.from_lines(kept).degree().tolist().count(1) == 4            # a 30 m gap is not invented


def test_specks_and_spurs_are_removed():
    prob = band_targets([CROSS[0]], 256, 256, [2.5])
    prob[0, 200:203, 50:53] = 1.0                                               # an isolated blob
    prob[0, 94:100, 59:62] = 1.0                                                # a short bump on the road
    pred = prob_to_lines(prob, 0.5)
    g = RoadGraph.from_lines(pred)
    assert g.degree().tolist().count(1) == 2 and (g.degree() >= 3).sum() == 0
    assert one(pred, [CROSS[0]])["f1"] > 0.97


def test_empty_and_blank_maps():
    assert prob_to_lines(np.zeros((1, 256, 256), np.float32), 0.5) == []
    assert prob_to_lines(np.zeros((256, 256), np.float32), 0.5) == []


def test_synthetic_network_roundtrip():
    from make_synth import random_network
    rng = np.random.default_rng(3)
    preds, refs, mpps = {}, {}, {}
    for i in range(40):
        lines = random_network(rng)
        mpp = float(rng.uniform(0.3, 0.6))
        refs[str(i)] = lines
        mpps[str(i)] = mpp
        preds[str(i)] = roundtrip(lines, mpp=mpp, half_width=1.5 / mpp)
    s = score_dataset(preds, refs, mpps, cfg=VEC)
    assert s["f1"] > 0.93 and s["apls"] > 0.85 and s["topo"] > 0.9, s
    r = score_dataset(preds, refs, mpps)                                         # organiser-style raster scorer
    assert r["f1"] > 0.93 and r["apls"] > 0.8 and r["topo"] > 0.65, r


# ----------------------------------------------------------------------------
# neighbourhood mosaics
# ----------------------------------------------------------------------------
def test_neighbourhood_mosaic(tmp_path):
    """A road running through two side-by-side tiles stays one straight line in the mosaic."""
    import torch
    from hotroad.dataset import Neighbourhood, RoadDataset
    from hotroad.io import imwrite_rgb

    rows = []
    for name, shade in (("a", 60), ("b", 180)):
        img = np.full((256, 256, 3), shade, dtype=np.uint8)
        path = tmp_path / f"{name}.png"
        imwrite_rgb(path, img)
        rows.append({"id": name, "image": str(path), "mpp": 0.3, "source": "t",
                     "lines": [np.array([[0.0, 100.0], [256.0, 100.0]])]})
    layout = {"a": (0, 0, 0), "b": (0, 1, 0)}
    hood = Neighbourhood(rows, layout)
    img, lines, valid = hood.build("a")
    assert img.shape == (768, 768, 3) and valid.shape == (768, 768)
    assert valid[256:512, 256:768].all() and valid.sum() == 2 * 256 * 256      # centre tile and its right neighbour
    assert img[300, 300, 0] == 60 and img[300, 600, 0] == 180
    xs = sorted(float(p[0]) for ln in lines for p in ln)
    assert xs == [256.0, 512.0, 512.0, 768.0] and all(abs(p[1] - 356.0) < 1e-9 for ln in lines for p in ln)
    assert hood.centre_box == (256.0, 256.0, 512.0, 512.0)

    torch.manual_seed(0)
    ds = RoadDataset(rows, [{"w_m": 6.0}, {"w_m": 2.0}], train=True, mosaic=hood,
                     aug={"mosaic_prob": 1.0, "photo_prob": 0.0, "cutout_prob": 0.0})
    for _ in range(5):
        item = ds[0]
        assert item["x"].shape == (3, 256, 256) and item["y"].shape == (2, 256, 256)
        assert float(item["y"].max()) <= 1.0 and float((item["y"] * (1 - item["valid"])).abs().max()) == 0.0
    # a tile without a known position falls back to the single-tile path
    lone = RoadDataset(rows + [{**rows[0], "id": "c"}], [{"w_m": 6.0}], train=True, mosaic=hood, aug={"mosaic_prob": 1.0})
    assert lone[2]["x"].shape == (3, 256, 256)


# ----------------------------------------------------------------------------
# post-processing options added on 2026-12-01
# ----------------------------------------------------------------------------
def _band_prob(value: float, row: int = 128, half: int = 3) -> np.ndarray:
    p = np.zeros((2, 256, 256), dtype=np.float32)
    p[:, row - half:row + half + 1, :] = value
    return p


def test_rescue_gives_weak_tiles_a_second_chance():
    from hotroad.postprocess import PostCfg, prob_to_lines

    weak = _band_prob(0.3)
    base = PostCfg(channel_weights=(0.0, 1.0), thr=0.5, upscale=1)
    assert prob_to_lines(weak, 0.3, base) == []
    lines = prob_to_lines(weak, 0.3, PostCfg(channel_weights=(0.0, 1.0), thr=0.5, upscale=1, rescue_thr=0.2))
    assert len(lines) == 1 and abs(float(np.median(lines[0][:, 1])) - 128.5) < 1.0
    # a confident tile is unaffected by the rescue settings
    strong = _band_prob(0.9)
    a = prob_to_lines(strong, 0.3, base)
    b = prob_to_lines(strong, 0.3, PostCfg(channel_weights=(0.0, 1.0), thr=0.5, upscale=1, rescue_thr=0.2))
    assert len(a) == len(b) == 1 and np.allclose(a[0], b[0])


def test_city_shift_moves_only_that_city_and_keeps_border_contact():
    from hotroad.postprocess import PostCfg, prob_to_lines, shift_lines

    strong = _band_prob(0.9)
    cfg = PostCfg(channel_weights=(0.0, 1.0), thr=0.5, upscale=1, city_shift_m={"stellenbosch": (0.0, 0.62)})
    assert PostCfg.from_dict(cfg.to_dict()).city_shift_m == {"stellenbosch": (0.0, 0.62)}
    plain = prob_to_lines(strong, 0.2477, PostCfg(channel_weights=(0.0, 1.0), thr=0.5, upscale=1))
    moved = prob_to_lines(strong, 0.2477, cfg)                        # Stellenbosch scale
    other = prob_to_lines(strong, 0.2953, cfg)                        # Freetown scale: untouched
    assert abs((np.median(moved[0][:, 1]) - np.median(plain[0][:, 1])) * 0.2477 - 0.62) < 0.02
    assert np.allclose(other[0], prob_to_lines(strong, 0.2953, PostCfg(channel_weights=(0.0, 1.0), thr=0.5, upscale=1))[0])
    # a vertical line touching the top and bottom borders still does after a diagonal move
    out = shift_lines([np.array([[100.0, 0.0], [100.0, 256.0]])], (3.0, 2.0), 256, 256)
    assert len(out) == 1 and np.allclose(out[0][[0, -1], 1], [0.0, 256.0]) and np.allclose(out[0][:, 0], 103.0)


def test_context_window_postprocessing():
    """Tile + margin: lines are built on the window and cut to the tile."""
    from hotroad.postprocess import PostCfg, prob_to_lines

    m, size = 32, 256
    cfg = PostCfg(channel_weights=(1.0,), thr=0.5, upscale=1, min_len_m=12.0, min_len_border_m=1.5)
    win = np.zeros((1, size + 2 * m, size + 2 * m), dtype=np.float32)
    win[0, m + 100 - 3:m + 100 + 4, :] = 0.9                      # a road through the whole window
    lines = prob_to_lines(win, 0.3, cfg, margin=m, present=np.ones((3, 3), bool))
    assert len(lines) == 1
    xs = np.sort(lines[0][:, 0])
    assert xs[0] == 0.0 and xs[-1] == 256.0 and np.all(np.abs(lines[0][:, 1] - 100.5) < 1.0)

    # the right-hand neighbour is unknown and the model saw nothing there: the line must still reach the border
    cut = win.copy()
    cut[:, :, m + size:] = 0.0
    present = np.ones((3, 3), bool)
    present[1, 2] = False
    lines = prob_to_lines(cut, 0.3, cfg, margin=m, present=present)
    assert len(lines) == 1 and np.sort(lines[0][:, 0])[-1] == 256.0

    # 4 m of road in the tile's corner: too short to keep on its own, kept when the window shows it goes on
    stub = np.zeros((1, size + 2 * m, size + 2 * m), dtype=np.float32)
    for k in range(-m, 14 + m):                                    # diagonal across the top-left corner
        x, y = m + 13 - k, m + k
        if 0 <= x < stub.shape[2] and 0 <= y < stub.shape[1]:
            stub[0, max(y - 3, 0):y + 4, max(x - 3, 0):x + 4] = 0.9
    alone = prob_to_lines(stub[:, m:m + size, m:m + size], 0.3, PostCfg(channel_weights=(1.0,), thr=0.5, upscale=1,
                                                                        min_len_m=12.0, min_len_border_m=8.0))
    with_ctx = prob_to_lines(stub, 0.3, PostCfg(channel_weights=(1.0,), thr=0.5, upscale=1, min_len_m=12.0,
                                                min_len_border_m=1.5), margin=m, present=np.ones((3, 3), bool))
    assert alone == [] and len(with_ctx) == 1
    assert with_ctx[0].min() >= 0.0 and with_ctx[0].max() <= 256.0


def test_stitch_window_plan_and_weights():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("infer_stitch", Path(__file__).resolve().parents[1] / "tools" / "infer_stitch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cells = {(0, 0), (1, 0), (5, 5)}
    assert mod.plan_windows(cells, 3) == [(-1, -1), (0, -1), (4, 4)]            # centred on each tile
    even = mod.plan_windows({(0, 0)}, 2)
    assert even == [(-1, -1), (-1, 0), (0, -1), (0, 0)]                          # every 2x2 window holding the tile
    w = mod.window_weight(8)
    assert w.shape == (8, 8) and w.min() > 0 and abs(float(w.max()) - 1.0) < 1e-6
    assert np.allclose(w, w[::-1]) and np.allclose(w, w.T) and w[0, 0] < w[3, 3]


def test_probability_cache_roundtrip(tmp_path):
    from hotroad.infer import load_probs, save_probs

    rng = np.random.default_rng(0)
    p = rng.random((3, 2, 8, 8)).astype(np.float32)
    save_probs(tmp_path / "a.npz", ["x", "y", "z"], p, np.array([0.1, 0.5, 0.9]), [0.3, 0.3, 0.25])
    a = load_probs(tmp_path / "a.npz")
    assert a["ids"] == ["x", "y", "z"] and a["margin"] == 0 and a["present"] is None
    assert np.abs(a["probs"].astype(np.float32) / 255 - p).max() <= 0.5 / 255 + 1e-6
    # uint8 input is stored as it is; context caches keep their margin and neighbour table
    present = np.ones((3, 3, 3), dtype=bool)
    save_probs(tmp_path / "b.npz", ["x", "y", "z"], a["probs"], None, [0.3, 0.3, 0.25], margin=2, present=present)
    b = load_probs(tmp_path / "b.npz")
    assert np.array_equal(b["probs"], a["probs"]) and b["margin"] == 2 and b["present"].shape == (3, 3, 3)
    assert np.isnan(b["presence"]).all()


def test_junction_straightening_moves_a_y_junction_to_the_crossing_point():
    """Two bands merging at a shallow angle: the skeleton junction sits early; the refit one at the crossing."""
    import cv2
    from hotroad.postprocess import PostCfg, prob_to_graph

    canvas = np.zeros((256, 256), dtype=np.uint8)
    cv2.line(canvas, (0, 128), (255, 128), 255, 21)                       # main road, 6 m wide at 0.3 m/px
    cv2.line(canvas, (20, 20), (160, 128), 255, 21)                       # side road meeting it at (160, 128)
    prob = (canvas.astype(np.float32) / 255.0)[None]
    base = PostCfg(channel_weights=(1.0,), thr=0.5, upscale=1, spur_m=3.0, min_len_m=4.0, bridge_m=0.0, border_px=0.0)
    g0 = prob_to_graph(prob, 0.3, base)
    j0 = [g0.xy[n] for n in g0.inc if g0.deg(n) >= 3]
    assert len(j0) == 1
    fixed = PostCfg(channel_weights=(1.0,), thr=0.5, upscale=1, spur_m=3.0, min_len_m=4.0, bridge_m=0.0, border_px=0.0,
                    junction_near_m=4.0, junction_far_m=14.0, junction_move_m=8.0)
    g1 = prob_to_graph(prob, 0.3, fixed)
    j1 = [g1.xy[n] for n in g1.inc if g1.deg(n) >= 3]
    assert len(j1) == 1
    true = np.array([160.5, 128.5])
    before, after = float(np.hypot(*(j0[0] - true))), float(np.hypot(*(j1[0] - true)))
    assert before > 6.0, before                                           # the thinning artefact is real (pixels)
    assert after < 5.0 and after < before / 3, (before, after)            # measured: 20.2 px -> 4.1 px
    # every edge still starts or ends exactly at its node
    for a, b, path in g1.edges.values():
        assert np.allclose(path[0], g1.xy[a]) and np.allclose(path[-1], g1.xy[b])


# ---------------------------------------------------------------- data-side additions (2026-12-01)
def test_junction_points_and_target():
    from hotroad.dataset import target_channels
    from hotroad.raster import junction_points, junction_target
    pts = junction_points(CROSS, 256, 256)                               # a T: one junction where the branch leaves
    assert len(pts) == 1 and np.hypot(*(pts[0] - (128.0, 100.0))) < 2.0
    assert len(junction_points([CROSS[0]], 256, 256)) == 0               # a plain road has none
    plus = [np.array([[20.0, 128.0], [236.0, 128.0]]), np.array([[128.0, 20.0], [128.0, 236.0]])]
    assert len(junction_points(plus, 256, 256)) == 1                     # lines that cross without a shared vertex
    disc = junction_target(CROSS, 256, 256, radius_px=6.0)
    assert disc.shape == (256, 256) and disc[100, 128] > 0.99 and disc[100, 150] == 0.0
    assert abs(float(disc.sum()) - np.pi * 36.0) < 12.0                  # area of the disc
    y = target_channels(CROSS, 256, 256, [{"w_m": 6.0}, {"w_m": 2.0}, {"kind": "junction", "r_m": 2.0}], 0.3)
    assert y.shape == (3, 256, 256) and y[2, 100, 128] > 0.99 and y[0, 100, 40] > 0.99 and y[2, 100, 40] == 0.0
    with pytest.raises(ValueError):
        target_channels(CROSS, 256, 256, [{"kind": "junction"}, {"w_m": 2.0}], 0.3)


def test_occlusion_covers_road_and_leaves_the_rest():
    from hotroad.augment import occlude_roads
    rng = np.random.default_rng(3)
    img = rng.integers(120, 255, (256, 256, 3), dtype=np.uint8)          # bright "roofs" everywhere ...
    img[116:140] = rng.integers(40, 70, (24, 256, 3), dtype=np.uint8)    # ... and a dark road surface
    road = [np.array([[0.0, 128.0], [256.0, 128.0]])]
    out = occlude_roads(np.random.default_rng(0), img, road, max_n=3)
    changed = np.any(out != img, axis=2)
    assert changed.any() and out.shape == img.shape and out.dtype == np.uint8
    ys = np.nonzero(changed)[0]
    assert ys.min() >= 128 - 20 and ys.max() <= 128 + 20                 # only a strip along the road is touched
    assert changed[128].sum() < 200                                      # and not the whole road
    assert np.array_equal(occlude_roads(np.random.default_rng(0), img, []), img)
    flat = np.full((256, 256, 3), 90, np.uint8)                          # nothing to hide the road with: left alone
    assert np.array_equal(occlude_roads(np.random.default_rng(0), flat, road), flat)


def test_mix_sampler_keeps_every_main_row():
    import torch
    from hotroad.dataset import MixSampler
    gen = torch.Generator()
    gen.manual_seed(0)
    sampler = MixSampler(100, [1.0] * 30 + [0.0] * 10, 0.2, gen)          # 25 extras per epoch, zero-weight rows never drawn
    order = list(sampler)
    assert len(order) == len(sampler) == 125
    assert sorted(i for i in order if i < 100) == list(range(100))
    extra = [i for i in order if i >= 100]
    assert len(extra) == 25 and len(set(extra)) == 25 and max(extra) < 130
    assert list(sampler) != order                                        # a new draw every epoch


def test_predicted_junction_adds_a_twig():
    from hotroad.raster import junction_target
    road = [np.array([[0.0, 128.0], [256.0, 128.0]])]
    bands = band_targets(road, 256, 256, [10.0, 3.4])
    side = [np.array([[90.0, 128.0], [90.0, 200.0]])]                    # a side road the road map does not show
    prob = np.concatenate([bands, junction_target(road + side, 256, 256, 6.0)[None]])
    cfg = PostCfg(channel_weights=(0.0, 1.0), min_len_m=0.0, spur_m=0.0, bridge_m=0.0, upscale=1)
    plain = prob_to_lines(prob, 0.3, cfg)
    assert len(plain) == 1
    with_twig = prob_to_lines(prob, 0.3, PostCfg(**{**cfg.to_dict(), "channel_weights": (0.0, 1.0), "junction_channel": 2, "twig_px": 3.0}))
    assert len(with_twig) == 2
    twig = min(with_twig, key=lambda ln: np.hypot(*(ln[-1] - ln[0])))
    assert abs(np.hypot(*(twig[-1] - twig[0])) - 3.0) < 0.2 and np.hypot(*(twig[0] - (90.0, 128.0))) < 3.0
    score = lambda lines: score_tile(lines, road + side, 0.25, HW, ScoreCfg(profile="raster"))    # noqa: E731
    a, b = score(plain), score(with_twig)
    assert b["t_hit"] > a["t_hit"]                                       # the junction's walk now counts
