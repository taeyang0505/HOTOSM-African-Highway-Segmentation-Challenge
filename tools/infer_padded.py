"""Single-tile inference on a padded tile (no neighbours involved).

    python -I tools/infer_padded.py --ckpt RUN/best.pt --data-dir DATA/zindi --folds F.csv --fold 0 \
        --pad 128 --mode reflect --tta d4 --out RUN/val_pad128.npz

Question this answers: how much of the gain of context inference comes from simply moving the tile
away from the network's image border (zero padding inside the convolutions), which a mirrored or
repeated border can also do without any other tile? Modes: reflect, edge, constant (black).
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
from hotroad.testlike import read_folds  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--csv", default="Train.csv")
    ap.add_argument("--folds")
    ap.add_argument("--fold", type=int)
    ap.add_argument("--pad", type=int, default=128)
    ap.add_argument("--mode", default="reflect", choices=["reflect", "edge", "constant", "symmetric"])
    ap.add_argument("--keep", type=int, default=0, help="store this many padded pixels around the tile as well")
    ap.add_argument("--tta", default="d4")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    device = get_device()
    model, cfg = load_checkpoint(args.ckpt, device)
    rows = load_rows(args.data_dir, args.csv, "images", cfg["data"]["origin"], cfg["data"]["default_mpp"], labels=False)
    if args.folds and args.fold is not None:
        fold_of = read_folds(args.folds)[0]
        rows = [r for r in rows if fold_of.get(r["id"]) == args.fold]
    pad, keep = args.pad, args.keep
    if keep > pad:
        raise SystemExit("--keep cannot exceed --pad")
    ids, probs, pres = [], [], []
    for s in range(0, len(rows), args.batch_size):
        part = rows[s:s + args.batch_size]
        x = np.stack([normalise(np.pad(imread_rgb(r["image"]), ((pad, pad), (pad, pad), (0, 0)), mode=args.mode)) for r in part])
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            p, q = forward_tta(model, torch.from_numpy(x).to(device), args.tta)
        size = x.shape[-1] - 2 * pad
        c = pad - keep
        probs.append(np.round(p.float()[:, :, c:c + size + 2 * keep, c:c + size + 2 * keep].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
        if q is not None:
            pres.append(q.float().cpu().numpy())
        ids.extend(r["id"] for r in part)
    present = np.zeros((len(ids), 3, 3), dtype=bool)
    present[:, 1, 1] = True                                    # no real neighbours: post-processing repeats the tile border
    save_probs(args.out, ids, np.concatenate(probs), np.concatenate(pres) if pres else None, [r["mpp"] for r in rows],
               margin=keep, present=present if keep else None)
    print(f"saved {args.out}: {len(ids)} tiles, pad {pad} ({args.mode}), kept margin {keep}")


if __name__ == "__main__":
    main()
