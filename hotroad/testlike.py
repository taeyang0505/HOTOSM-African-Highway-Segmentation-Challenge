"""Make validation resemble what the leaderboard measures.

Facts measured on the data (docs/STATUS.md):
- the train/test split is made of spatial blocks and a test tile never touches a training tile;
- the test set has a different city mix from the training set;
- the public leaderboard scores only ~28% of the 4,548 test tiles.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

CITIES = ("freetown", "nairobi", "stellenbosch")
TEST_TILES = 4548
PUBLIC_SHARE = 0.28


def city_of(mpp: float) -> str:
    """Zoom-19 tiles: metres per pixel = 0.298582 * cos(latitude), which separates the three cities."""
    return "stellenbosch" if mpp < 0.27 else "nairobi" if mpp > 0.297 else "freetown"


def read_layout(path, split: str = "train") -> Dict[str, Tuple[int, int, int]]:
    """ID -> (component, x, y) for the tiles of one split ("train" or "test") in tools/eda_layout.py's layout.csv."""
    out = {}
    with Path(path).open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["split"] == split:
                out[row["ID"]] = (int(row["component"]), int(row["x"]), int(row["y"]))
    return out


def read_folds(path) -> Tuple[Dict[str, int], Dict[str, str]]:
    fold, group = {}, {}
    with Path(path).open(encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            fold[row["ID"]] = int(row["fold"])
            group[row["ID"]] = row.get("group", row["ID"])
    return fold, group


def interior_tiles(ids: Iterable[str], layout: Dict[str, Tuple[int, int, int]], fold: Dict[str, int]) -> Dict[str, bool]:
    """True for validation tiles none of whose 8 neighbours was trained on (i.e. belongs to another fold).

    Those tiles sit at least one tile away from any training tile, like every test tile does."""
    at = {pos: tile for tile, pos in layout.items()}
    out = {}
    for tile in ids:
        if tile not in layout:
            out[tile] = True
            continue
        comp, x, y = layout[tile]
        own = fold.get(tile)
        touches = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                other = at.get((comp, x + dx, y + dy))
                if other is not None and other != tile and fold.get(other, own) != own:
                    touches = True
        out[tile] = not touches
    return out


def city_weights(val_mpp: Dict[str, float], test_mpp: Sequence[float]) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Per-tile weights that turn the validation city mix into the test city mix.

    Returns (weights, test shares). A city absent from validation cannot be represented;
    the remaining cities are renormalised."""
    test_cities = [city_of(m) for m in test_mpp]
    share = {c: test_cities.count(c) / len(test_cities) for c in CITIES}
    val_cities = {t: city_of(m) for t, m in val_mpp.items()}
    count = {c: sum(1 for v in val_cities.values() if v == c) for c in CITIES}
    present = sum(share[c] for c in CITIES if count[c])
    weights = {t: (share[c] / present) / (count[c] / len(val_cities)) for t, c in val_cities.items()}
    return weights, share


def bootstrap_public(tiles: Dict[str, dict], weights: Dict[str, float], groups: Dict[str, str], aggregate_fn,
                     n_tiles: int = int(TEST_TILES * PUBLIC_SHARE), rounds: int = 300, seed: int = 0) -> np.ndarray:
    """Scores of `rounds` simulated public leaderboards: whole spatial cells are drawn with
    replacement until about `n_tiles` tiles are collected (tiles of one cell are correlated)."""
    by_group: Dict[str, List[str]] = {}
    for tile in tiles:
        by_group.setdefault(groups.get(tile, tile), []).append(tile)
    names = sorted(by_group)
    rng = np.random.default_rng(seed)
    out = np.empty(rounds)
    for r in range(rounds):
        chosen: List[str] = []
        while len(chosen) < n_tiles:
            chosen.extend(by_group[names[int(rng.integers(len(names)))]])
        out[r] = aggregate_fn([tiles[t] for t in chosen], [weights[t] for t in chosen])["score"]
    return out
