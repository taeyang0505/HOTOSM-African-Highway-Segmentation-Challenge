"""Conformance of the raster scorer with the expected values listed in the organiser's
repository tests (docs/SCORER_NOTES.md section 1.5). 1 m per pixel, 160 x 320 canvas."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.scorer_raster import (apls_graphs, apls_side, draw_mask, drop_small_fragments, line_counts,  # noqa: E402
                                   mask_to_graph, midpoints, topo_counts)

H, W = 160, 320


def canvas():
    return np.zeros((H, W), dtype=bool)


def row(c0, c1, r=20):
    m = canvas()
    m[r, c0:c1 + 1] = True
    return m


def tee():
    m = row(0, 300)
    m[21:121, 150] = True
    return m


def rect():
    m = canvas()
    m[20, 10:71] = m[60, 10:71] = True
    m[20:61, 10] = m[20:61, 70] = True
    return m


def graph(m):
    return mask_to_graph(m, 1.0)


def lengths(g):
    return sorted(round(float(v), 6) for v in g.lengths)


def test_graph_shapes():
    g = graph(row(0, 100))
    assert g.n == 2 and lengths(g) == [100.0]
    g = graph(tee())
    assert g.n == 4 and lengths(g) == [100.0, 150.0, 150.0]
    corner = row(10, 50)
    corner[20:61, 50] = True
    assert graph(corner).n == 2 and len(graph(corner).edges) == 1
    stair = canvas()
    for k in range(20):
        stair[20 + k, 10 + 2 * k] = stair[20 + k, 11 + 2 * k] = True
    assert graph(stair).n == 2 and len(graph(stair).edges) == 1
    g = graph(rect())
    assert g.n == 1 and len(g.edges) == 1 and g.edges[0][0] == g.edges[0][1]
    assert 195 < g.lengths[0] <= 200                           # the walk cuts the three far corners diagonally
    one = canvas()
    one[5, 5] = True
    assert graph(one).n == 1 and len(graph(one).edges) == 0
    two = canvas()
    two[5, 5:7] = True
    assert graph(two).n == 2 and len(graph(two).edges) == 1


def test_fragment_filter():
    block = canvas()
    block[5:7, 5:7] = True
    single = canvas()
    single[5, 5] = True
    for m in (row(10, 14), single, block):
        assert not drop_small_fragments(m, 1.0).any()
    for m in (row(10, 40), rect()):
        assert (drop_small_fragments(m, 1.0) == m).all()
    both = row(10, 40) | block
    assert (drop_small_fragments(both, 1.0) == row(10, 40)).all()


def test_midpoints():
    assert midpoints(30, 50) == []
    assert midpoints(45, 50) == [22.5]
    assert np.allclose(midpoints(120, 50), [40, 80])
    assert np.allclose(midpoints(300, 50), [50, 100, 150, 200, 250])
    assert midpoints(7.0, 10) == [] and midpoints(9.0, 10) == [4.5] and len(midpoints(25.0, 10)) == 2


def test_apls_reference_cases():
    ref = graph(row(0, 300))
    kw = dict(snap_m=4.0, spacing=50.0, min_path=0.0)
    assert apls_graphs(ref, graph(row(0, 300)), **kw) == pytest.approx(1.0)
    assert apls_graphs(ref, graph(row(0, 300, r=22)), **kw) == pytest.approx(1.0)
    assert apls_graphs(ref, graph(row(0, 300, r=26)), **kw) == 0.0
    gap = row(0, 300)
    gap[20, 145:156] = False
    assert apls_side(ref, graph(gap), 4.0, 50.0, 0.0) == pytest.approx(6 / 21)
    assert apls_side(graph(gap), ref, 4.0, 50.0, 0.0) == pytest.approx(1.0)
    assert apls_graphs(ref, graph(gap), **kw) == pytest.approx(0.444, abs=1e-3)
    assert apls_side(graph(tee()), ref, 4.0, 50.0, 0.0) == pytest.approx(1 - 15 / 36)
    assert apls_graphs(graph(tee()), ref, **kw) == pytest.approx(0.737, abs=1e-3)


def test_apls_tile_rules():
    ref = graph(row(0, 300))
    empty = graph(canvas())
    assert apls_graphs(empty, empty) is None                    # nothing on either side: tile skipped
    assert apls_graphs(ref, empty) == 0.0 and apls_graphs(empty, ref) == 0.0
    short = graph(row(0, 5))
    assert apls_graphs(short, short) is None                    # no path of 10 m in the reference: skipped


def test_topo_reference_cases():
    kw = dict(radius=150.0, interval=30.0, hole=5.0, seeds=[0])
    ref = graph(row(0, 120))
    assert topo_counts(ref, graph(row(0, 120)), **kw) == (5, 0, 0)
    gap = row(0, 120)
    gap[20, 50:71] = False
    assert topo_counts(ref, graph(gap), **kw) == (2, 1, 3)
    assert topo_counts(ref, graph(row(0, 120, r=40)), **kw) == (0, 0, 5)
    assert topo_counts(ref, graph(canvas()), **kw) == (0, 0, 5)
    assert topo_counts(graph(row(0, 20)), graph(row(0, 20)), **kw) == (2, 0, 0)
    assert topo_counts(graph(row(0, 300)), graph(row(0, 300)), **kw) == (1, 0, 0)
    twice = row(0, 120) | row(0, 120, r=22)
    twice[21, 60] = True
    assert topo_counts(ref, graph(twice), **kw) == (5, 5, 0)


def test_rasterisation_truncates_and_line_f1():
    m = draw_mask([np.array([[10.9, 5.9], [20.2, 5.1]])], 16, 32)
    assert m[5, 10:21].all() and m.sum() == 11                  # coordinates are truncated, not rounded
    assert draw_mask([np.array([[0.0, 3.0], [32.0, 3.0]])], 16, 32)[3].sum() == 32   # x = width is clipped
    ref, pred = row(0, 100), row(0, 100, r=23)
    assert line_counts(pred, ref, 0.3)[0] == 101                # 3 px * 0.3 m = 0.9 m: inside
    assert line_counts(pred, ref, 0.35)[0] == 0                 # 1.05 m: outside
    assert line_counts(canvas(), ref, 0.3) == (0, 0, 0, 101)
