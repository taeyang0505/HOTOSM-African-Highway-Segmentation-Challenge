"""Conformance of the vector scorer with the expected values listed in the organiser's
repository tests (docs/SCORER_NOTES.md section 2.6). Metres, tile = [0, 64] x [0, 64]."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.metrics import ScoreCfg, aggregate, score_dataset  # noqa: E402
from hotroad.scorer_vector import ScoreGraph, clean_network, score_roads, score_tile_vector  # noqa: E402

SIZE = 64.0
ROAD = [np.array([[2.5, 32.0], [61.5, 32.0]])]
CROSS = ROAD + [np.array([[32.0, 2.5], [32.0, 61.5]])]
CFG = ScoreCfg(profile="vector")


def moved(lines, dx=0.0, dy=0.0):
    return [ln + np.array([dx, dy]) for ln in lines]


def summary(pred, ref):
    return aggregate([score_roads(pred, ref, SIZE)], CFG)


def length(roads):
    return sum(r.length for r in roads)


def test_cleaning():
    assert length(clean_network([np.array([[1.0, 32.0], [61.0, 32.0]]), np.array([[2.0, 32.0], [2.0, 32.5]])], SIZE)) == pytest.approx(60.0)
    square = [np.array([[10.0, 10.0], [30.0, 10.0], [30.0, 30.0], [10.0, 30.0], [10.0, 10.0]])]
    assert length(clean_network(square, SIZE)) == pytest.approx(80.0)
    junk = CROSS + [np.array([[40.0, 32.0], [40.0, 32.001]]),                    # 1 mm spur
                    np.array([[10.0, 50.0], [10.001, 50.0]])]                    # 1 mm fragment
    assert length(clean_network(junk, SIZE)) == pytest.approx(length(clean_network(CROSS, SIZE)))
    dashes = [np.array([[2.5 + 6 * k, 32.0], [7.0 + 6 * k, 32.0]]) for k in range(10)]
    assert clean_network(dashes, SIZE) == []                                     # every 4.5 m piece is under 5 m
    assert clean_network([], SIZE) == []


def test_control_points():
    assert len(ScoreGraph(clean_network(ROAD, SIZE)).control) == 7
    split = [np.array([[2.5, 32.0], [20.0, 32.0]]), np.array([[40.0, 32.0], [20.0, 32.0]]), np.array([[40.0, 32.0], [61.5, 32.0]])]
    assert len(ScoreGraph(clean_network(split, SIZE)).control) == 7


def test_identical_maps_score_one():
    tiles = [score_roads(CROSS, CROSS, SIZE), score_roads(ROAD, ROAD, SIZE), score_roads([], [], SIZE)]
    s = aggregate(tiles, CFG)
    assert s["f1"] == pytest.approx(1.0) and s["apls"] == pytest.approx(1.0) and s["topo"] == pytest.approx(1.0)
    assert s["score"] == pytest.approx(1.0) and s["apls_tiles"] == 2


def test_line_f1_falls_between_one_and_two_metres():
    for dy, want in ((0.9, 1.0), (1.5, 0.5), (2.5, 0.0)):
        assert summary(moved(ROAD, dy=dy), ROAD)["f1"] == pytest.approx(want, abs=0.01)


def test_snap_limit_is_four_metres():
    s = summary(moved(CROSS, dx=3.5), CROSS)
    assert s["apls"] > 0.9 and s["topo"] > 0.9
    assert summary(moved(ROAD, dy=3.5), ROAD)["f1"] == 0.0
    far = summary(moved(ROAD, dy=4.5), ROAD)
    assert far["apls"] == 0.0 and far["topo"] == 0.0


def test_gap_and_duplicates():
    gap = [np.array([[2.5, 32.0], [14.0, 32.0]]), np.array([[24.0, 32.0], [61.5, 32.0]]), CROSS[1]]
    s = summary(gap, CROSS)
    assert s["f1"] > 0.9 and s["apls"] < 0.85 and s["topo"] < 0.95
    twice = summary(ROAD + moved(ROAD, dy=0.5), ROAD)
    assert twice["precision"] == pytest.approx(0.5, abs=0.01) and twice["apls"] == pytest.approx(1.0) and twice["topo"] == pytest.approx(1.0)
    dashes = [np.array([[2.5 + 6 * k, 32.0], [7.0 + 6 * k, 32.0]]) for k in range(10)]
    broken = summary(dashes, ROAD)
    assert broken["f1"] == 0.0 and broken["apls"] == 0.0
    extra = summary(ROAD + [np.array([[2.5, 5.0], [61.5, 5.0]])], ROAD)
    assert extra["precision"] == pytest.approx(0.5, abs=0.01) and extra["topo_p"] < 0.6 and extra["apls"] < 1.0


def test_half_a_road():
    s = summary([np.array([[0.0, 0.0], [32.0, 32.0]])], [np.array([[0.0, 0.0], [64.0, 64.0]])])
    assert s["topo_r"] == pytest.approx(0.5, abs=0.15) and s["topo_p"] > 0.95


def test_empty_tiles():
    stub = [np.array([[10.0, 10.0], [18.0, 10.0]])]
    tiles = [score_roads(ROAD, ROAD, SIZE), score_roads(ROAD, [], SIZE), score_roads([], stub, SIZE)]
    assert [t["apls"] for t in tiles] == [pytest.approx(1.0), None, None]      # false roads on an empty tile do not touch APLS
    s = aggregate(tiles, CFG)
    assert s["apls"] == pytest.approx(1.0) and s["apls_tiles"] == 1 and s["precision"] < 1.0 and s["topo_p"] < 1.0


def test_pixel_interface():
    ref = [np.array([[10.0, 128.0], [246.0, 128.0]])]
    sub = [np.array([[10.0, 130.0], [246.0, 130.0]])]
    t = score_tile_vector(sub, ref, 0.25, (256, 256))
    assert t["n_r"] == pytest.approx(59.0) and t["hit_r"] / t["n_r"] == pytest.approx(1.0, abs=1e-6)
    s = score_dataset({"a": sub, "b": []}, {"a": ref, "b": []}, {"a": 0.25, "b": 0.25}, cfg=CFG)
    assert s["f1"] == pytest.approx(1.0, abs=1e-6)
