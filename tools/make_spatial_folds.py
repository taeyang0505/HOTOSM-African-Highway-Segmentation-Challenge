"""Spatial-block validation folds from the recovered tile layout (tools/eda_layout.py).

    python -I tools/make_spatial_folds.py --layout /path/to/eda/layout.csv --out /path/to/zindi/folds_spatial.csv

The competition split keeps whole spatial blocks apart (train and test tiles are never
neighbours), so validation must hold out whole blocks too: a random split would put a
validation tile right next to its training neighbours and overstate the score.
Training tiles are grouped into square cells of --block x --block tiles inside each
connected region (the test blocks are about 10 x 10 tiles); every cell goes to one
fold, dealt out largest first to the currently smallest fold to keep folds balanced.
Cells of one region still touch each other, unlike the real split, which leaves a
one-tile gap: expect the validation score to be slightly optimistic.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--block", type=int, default=10)
    args = ap.parse_args()
    blocks = defaultdict(list)
    with Path(args.layout).open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["split"] == "train":
                key = (int(row["component"]), int(row["x"]) // args.block, int(row["y"]) // args.block)
                blocks[key].append(row["ID"])
    fold_size = [0] * args.k
    fold_of = {}
    for comp, tiles in sorted(blocks.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        fold = min(range(args.k), key=lambda f: (fold_size[f], f))
        fold_size[fold] += len(tiles)
        for tile in tiles:
            fold_of[tile] = (fold, "_".join(str(v) for v in comp))
    with Path(args.out).open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["ID", "fold", "group"])
        for tile in sorted(fold_of):
            writer.writerow([tile, *fold_of[tile]])
    sizes = sorted((len(v) for v in blocks.values()), reverse=True)
    print(f"{len(fold_of)} train tiles in {len(blocks)} blocks (largest {sizes[:6]}); tiles per fold {fold_size}")


if __name__ == "__main__":
    main()
