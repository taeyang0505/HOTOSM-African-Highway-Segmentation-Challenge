"""Inference with spatial context: every tile is predicted inside the mosaic of its neighbours.

    python -I tools/infer_mosaic.py --ckpt RUN/best.pt --data-dir DATA/zindi --layout DATA/eda/layout.csv \
        --folds DATA/zindi/folds_spatial.csv --fold 0 --out RUN/val_mosaic.npz --tta d4

The layout (tools/eda_layout.py) says which tiles touch. A (2*ring+1)^2 block of tiles around the
target is assembled, the network runs on the whole block, and only the centre tile's probabilities
are kept. With --fold only tiles of that validation fold are used as context, so nothing the model
was trained on leaks into the measurement. Neighbours that are unknown stay black.

NOTE (rules): on the test set this would combine several test tiles in one forward pass. Whether the
organisers accept that has not been confirmed, so this script is used on training tiles only, to
measure what context is worth. See docs/STATUS.md.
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--csv", default="Train.csv")
    ap.add_argument("--layout", required=True)
    ap.add_argument("--folds")
    ap.add_argument("--fold", type=int)
    ap.add_argument("--ring", type=int, default=1, help="tiles of context on each side")
    ap.add_argument("--margin", type=int, default=0, help="crop the block to this many context pixels per side (0 = whole block)")
    ap.add_argument("--keep", type=int, default=0,
                    help="also store this many context pixels around each tile (for context-aware post-processing)")
    ap.add_argument("--tta", default="d4")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = get_device()
    model, cfg = load_checkpoint(args.ckpt, device)
    rows = load_rows(args.data_dir, args.csv, "images", cfg["data"]["origin"], cfg["data"]["default_mpp"], labels=False)
    split = "train" if args.csv == "Train.csv" else "test"
    layout = read_layout(args.layout, split)
    usable = {r["id"] for r in rows}
    if args.folds and args.fold is not None:
        fold_of = read_folds(args.folds)[0]
        rows = [r for r in rows if fold_of.get(r["id"]) == args.fold]
        usable = {r["id"] for r in rows}                     # context only from the same (unseen) fold
    if args.limit:
        rows = rows[: args.limit]
    at = {pos: t for t, pos in layout.items() if t in usable}
    image_of = {r["id"]: r["image"] for r in load_rows(args.data_dir, args.csv, "images", labels=False)}
    size, ring = 256, args.ring
    side = size * (2 * ring + 1)
    lo = ring * size - (args.margin if args.margin else ring * size)
    hi = side - lo
    if args.keep > ring * size - lo:
        raise SystemExit("--keep cannot exceed the context given to the network")
    cache = {}

    def tile(t):
        if t not in cache:
            if len(cache) > 4000:
                cache.clear()
            cache[t] = imread_rgb(image_of[t])
        return cache[t]

    ids, probs, n_ctx, present = [], [], [], []
    batch, meta = [], []

    def flush():
        if not batch:
            return
        x = torch.from_numpy(np.stack(batch)).to(device)
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            p, _ = forward_tta(model, x, args.tta)
        p = p.float()
        c = ring * size - lo - args.keep
        probs.append(np.round(p[:, :, c:c + size + 2 * args.keep, c:c + size + 2 * args.keep].clamp(0, 1).cpu().numpy() * 255)
                     .astype(np.uint8))
        ids.extend(meta)
        batch.clear()
        meta.clear()

    for r in rows:
        t = r["id"]
        canvas = np.zeros((side, side, 3), dtype=np.uint8)
        found = 0
        near = np.zeros((3, 3), dtype=bool)
        near[1, 1] = True
        if t in layout:
            comp, x0, y0 = layout[t]
            for dy in range(-ring, ring + 1):
                for dx in range(-ring, ring + 1):
                    other = t if (dx == 0 and dy == 0) else at.get((comp, x0 + dx, y0 + dy))
                    if other is None:
                        continue
                    found += (dx, dy) != (0, 0)
                    if abs(dx) <= 1 and abs(dy) <= 1:
                        near[dy + 1, dx + 1] = True
                    canvas[(dy + ring) * size:(dy + ring + 1) * size, (dx + ring) * size:(dx + ring + 1) * size] = tile(other)
        else:
            canvas[ring * size:(ring + 1) * size, ring * size:(ring + 1) * size] = tile(t)
        n_ctx.append(found)
        present.append(near)
        batch.append(normalise(canvas[lo:hi, lo:hi]))
        meta.append(t)
        if len(batch) == args.batch_size:
            flush()
    flush()
    mpp = {r["id"]: r["mpp"] for r in rows}
    order = {t: k for k, t in enumerate(r["id"] for r in rows)}
    save_probs(args.out, ids, np.concatenate(probs), None, [mpp[t] for t in ids],
               margin=args.keep, present=np.stack([present[order[t]] for t in ids]))
    n_ctx = np.array(n_ctx)
    full = (2 * ring + 1) ** 2 - 1
    print(f"saved {args.out}: {len(ids)} tiles; context tiles found per tile: mean {n_ctx.mean():.1f} of {full}, "
          f"all present on {100 * (n_ctx == full).mean():.0f}%, none on {100 * (n_ctx == 0).mean():.0f}%")


if __name__ == "__main__":
    main()
