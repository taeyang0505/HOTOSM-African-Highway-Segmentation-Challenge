"""Context inference by stitching: overlapping windows over each group of touching tiles.

    python -I tools/infer_stitch.py --ckpt RUN/best.pt [more.pt ...] --data-dir DATA/zindi --layout DATA/eda/layout.csv \
        --folds DATA/zindi/folds_spatial.csv --fold 0 --window 3 --keep 64 --tta flip --out RUN/val_stitch.npz

Tiles that touch (layout from tools/eda_layout.py) are laid out on one canvas. A window of
`--window` x `--window` tiles slides over it one tile at a time; every window's whole output is
blended into the canvas with weights that fall off towards the window's border, so each pixel is
predicted mostly by windows that show its surroundings and several window positions are averaged.
Per tile, the probabilities of the tile plus `--keep` pixels around it are stored
(hotroad.postprocess.prob_to_lines(margin=...) builds the road graph on that and cuts it to the tile).

With --fold only tiles of that validation fold are put on the canvas (nothing the model trained on).
Several checkpoints are averaged.

NOTE (rules): on the test set this combines neighbouring test tiles in one forward pass - a transductive
use of test images. Whether a submission built from it is entered is the user's decision
(docs/STATUS.md section 4).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.dataset import load_rows, normalise  # noqa: E402
from hotroad.infer import forward_tta, get_device, load_checkpoint, save_probs  # noqa: E402
from hotroad.io import imread_rgb  # noqa: E402
from hotroad.testlike import read_folds, read_layout  # noqa: E402

SIZE = 256


def window_weight(n_px: int) -> np.ndarray:
    """Pyramid: 0.5 px at the border rising linearly to the centre; never zero."""
    ramp = np.minimum(np.arange(n_px) + 0.5, n_px - np.arange(n_px) - 0.5).astype(np.float32)
    return np.outer(ramp, ramp) / float(ramp.max() ** 2)


def plan_windows(cells: set, n: int):
    """Window origins (tile units) for a set of occupied cells.

    Odd n: one window centred on every occupied cell. Even n: every window holding at least one cell."""
    out = set()
    if n % 2 == 1:
        h = n // 2
        out = {(i - h, j - h) for i, j in cells}
    else:
        for i, j in cells:
            for di in range(n):
                for dj in range(n):
                    out.add((i - di, j - dj))
    return sorted(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--csv", default="Train.csv")
    ap.add_argument("--layout", required=True)
    ap.add_argument("--folds")
    ap.add_argument("--fold", type=int)
    ap.add_argument("--window", type=int, default=3, help="window side in tiles")
    ap.add_argument("--keep", type=int, default=64)
    ap.add_argument("--stride", type=int, default=SIZE,
                    help="window step in pixels (default one tile). A smaller step with --window 1 keeps every forward pass at the "
                         "256-px training size, for encoders that do not carry over to larger inputs (plain ViTs)")
    ap.add_argument("--tta", default="flip")
    ap.add_argument("--scales", default="1",
                    help="comma-separated input scales averaged per window (scale TTA), e.g. 1,1.25. Each scaled view is resized "
                         "back to the window before averaging. Default 1 = no scale TTA (unchanged behaviour)")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--limit-components", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if not 0 <= args.keep <= SIZE:
        raise SystemExit("--keep must be between 0 and 256")
    scales = [float(s) for s in args.scales.split(",") if s.strip()]
    if not scales or min(scales) <= 0:
        raise SystemExit("--scales must be positive numbers")

    device = get_device()
    models = []
    cfg = None
    for path in args.ckpt:
        model, cfg = load_checkpoint(path, device)
        models.append(model)
    rows = load_rows(args.data_dir, args.csv, "images", cfg["data"]["origin"], cfg["data"]["default_mpp"], labels=False)
    if args.folds and args.fold is not None:
        fold_of = read_folds(args.folds)[0]
        rows = [r for r in rows if fold_of.get(r["id"]) == args.fold]
    by_id = {r["id"]: r for r in rows}
    layout = read_layout(args.layout, "train" if args.csv == "Train.csv" else "test")
    groups = {}
    for t in by_id:
        if t in layout:
            comp, x, y = layout[t]
            groups.setdefault(("c", comp), {})[(x, y)] = t
        else:
            groups[("solo", t)] = {(0, 0): t}
    # two tiles on one cell (rare layout clash): keep the first, predict the rest on their own
    for key in list(groups):
        seen = {}
        for cell, t in list(groups[key].items()):
            seen.setdefault(cell, t)
        groups[key] = seen
    placed = {t for g in groups.values() for t in g.values()}
    for t in by_id:
        if t not in placed:
            groups[("solo", t)] = {(0, 0): t}
    order = sorted(groups, key=lambda k: -len(groups[k]))
    if args.limit_components:
        order = order[: args.limit_components]

    n, keep, stride = args.window, args.keep, args.stride
    if SIZE % stride:
        raise SystemExit("--stride must divide 256")
    weight = window_weight(n * SIZE)
    weight_t = torch.from_numpy(weight).to(device)
    ids, out_probs, out_present = [], [], []
    done_windows = 0
    for key in order:
        cells = groups[key]
        xs, ys = [c[0] for c in cells], [c[1] for c in cells]
        pad = n - 1 if stride == SIZE else n
        x0, y0 = min(xs) - pad, min(ys) - pad
        gw, gh = max(xs) - min(xs) + 1 + 2 * pad, max(ys) - min(ys) + 1 + 2 * pad
        canvas = np.zeros((gh * SIZE, gw * SIZE, 3), dtype=np.uint8)
        for (x, y), t in cells.items():
            img = imread_rgb(by_id[t]["image"])
            canvas[(y - y0) * SIZE:(y - y0 + 1) * SIZE, (x - x0) * SIZE:(x - x0 + 1) * SIZE] = img
        acc = None
        wsum = np.zeros((gh * SIZE, gw * SIZE), dtype=np.float32)
        if stride == SIZE:
            origins = [((i - x0) * SIZE, (j - y0) * SIZE) for i, j in plan_windows(set(cells), n)]
        else:                                     # pixel origins: every stride-aligned window that overlaps an occupied tile
            win, got = n * SIZE, set()
            for (cx, cy) in cells:
                px, py = (cx - x0) * SIZE, (cy - y0) * SIZE
                for oy in range(py - win + stride, py + SIZE, stride):
                    for ox in range(px - win + stride, px + SIZE, stride):
                        if 0 <= ox <= gw * SIZE - win and 0 <= oy <= gh * SIZE - win:
                            got.add((ox, oy))
            origins = sorted(got)
        for s in range(0, len(origins), args.batch_size):
            part = origins[s:s + args.batch_size]
            x = torch.from_numpy(np.stack([
                normalise(canvas[oy:oy + n * SIZE, ox:ox + n * SIZE]) for ox, oy in part
            ])).to(device)
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                p = None
                hw = x.shape[-2:]
                for model in models:
                    for sc in scales:
                        if sc == 1.0:
                            xs_in = x
                        else:                     # multiple of 32 so every encoder stride divides it
                            side = [max(32, int(round(d * sc / 32.0)) * 32) for d in hw]
                            xs_in = torch.nn.functional.interpolate(x, size=side, mode="bilinear", align_corners=False)
                        q, _ = forward_tta(model, xs_in, args.tta)
                        q = q.float()
                        if q.shape[-2:] != hw:
                            q = torch.nn.functional.interpolate(q, size=hw, mode="bilinear", align_corners=False)
                        p = q if p is None else p + q
            p = (p / (len(models) * len(scales)) * weight_t).cpu().numpy()
            if acc is None:
                acc = np.zeros((p.shape[1], gh * SIZE, gw * SIZE), dtype=np.float32)
            for k, (ox, oy) in enumerate(part):
                ys_, xs_ = slice(oy, oy + n * SIZE), slice(ox, ox + n * SIZE)
                acc[:, ys_, xs_] += p[k]
                wsum[ys_, xs_] += weight
            done_windows += len(part)
        acc /= np.maximum(wsum, 1e-6)[None]
        for (x, y), t in sorted(cells.items(), key=lambda kv: kv[1]):
            cy, cx = (y - y0) * SIZE, (x - x0) * SIZE
            out_probs.append(np.round(np.clip(acc[:, cy - keep:cy + SIZE + keep, cx - keep:cx + SIZE + keep], 0, 1) * 255).astype(np.uint8))
            near = np.array([[(x + dx, y + dy) in cells for dx in (-1, 0, 1)] for dy in (-1, 0, 1)], dtype=bool)
            out_present.append(near)
            ids.append(t)
        del acc, wsum, canvas
    mpp = [by_id[t]["mpp"] for t in ids]
    present = np.stack(out_present)
    save_probs(args.out, ids, np.stack(out_probs), None, mpp, margin=keep, present=present)
    n_ctx = present.reshape(len(ids), -1).sum(1) - 1
    print(f"saved {args.out}: {len(ids)} tiles in {len(order)} groups, {done_windows} windows of {n}x{n} tiles "
          f"({done_windows * n * n / max(len(ids), 1):.1f} tile-forwards per tile and view); neighbours per tile: mean {n_ctx.mean():.1f} of 8")


if __name__ == "__main__":
    main()
