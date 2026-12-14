"""Inference: probability maps with test-time augmentation, checkpoint ensembling, caches.

    python -m hotroad.infer --ckpt runs/a/best.pt runs/b/best.pt \
        --data-dir data/zindi --csv Test.csv --out probs/test_ab.npz --tta d4
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import RoadDataset, load_rows
from .model import build_model

TTA_VIEWS = {
    "none": [(0, False)],
    "flip": [(0, False), (0, True)],
    "d4": [(k, f) for k in range(4) for f in (False, True)],
}


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def forward_tta(model, x: torch.Tensor, tta: str = "none", agg: str = "mean") -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Returns (probabilities (B, C, H, W), presence probability (B,) or None)."""
    views = TTA_VIEWS[tta]
    acc = None
    pres = None
    for k, flip in views:
        xv = torch.rot90(x, k, (2, 3)) if k else x
        if flip:
            xv = xv.flip(3)
        out = model(xv)
        p = torch.sigmoid(out["logits"].float())
        if flip:
            p = p.flip(3)
        if k:
            p = torch.rot90(p, -k, (2, 3))
        if agg == "max":
            acc = p if acc is None else torch.maximum(acc, p)
        elif agg == "gmean":
            lp = torch.log(p.clamp_min(1e-6))
            acc = lp if acc is None else acc + lp
        else:
            acc = p if acc is None else acc + p
        if "presence" in out:
            q = torch.sigmoid(out["presence"].float())
            pres = q if pres is None else pres + q
    if agg == "gmean":
        acc = torch.exp(acc / len(views))
    elif agg != "max":
        acc = acc / len(views)
    if pres is not None:
        pres = pres / len(views)
    return acc, pres


@torch.no_grad()
def predict_loader(model, loader: DataLoader, device, tta: str = "none", agg: str = "mean", amp: bool = False):
    """Yields (ids, probs float32 (B, C, H, W), presence float32 (B,) or None) per batch."""
    model.eval()
    use_amp = amp and device.type == "cuda"
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            prob, pres = forward_tta(model, x, tta, agg)
        yield batch["id"], prob.cpu().numpy(), (None if pres is None else pres.cpu().numpy())


def load_checkpoint(path, device) -> Tuple[torch.nn.Module, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    model = build_model({**cfg["model"], "pretrained": False, "out_channels": len(cfg["targets"]),
                         "orient_bins": int((cfg.get("aux") or {}).get("orient_bins", 0))})
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), cfg


def save_probs(path, ids: Sequence[str], probs: np.ndarray, presence: Optional[np.ndarray], mpp: Sequence[float],
               margin: int = 0, present: Optional[np.ndarray] = None) -> None:
    """Probabilities are stored as uint8 (1/255 steps): small, and plenty for thresholding.

    margin / present: context caches keep `margin` pixels around each tile and, per tile, a 3x3 table of
    which neighbours supplied imagery (see hotroad.postprocess.prob_to_lines)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    extra = {}
    if margin:
        extra["margin"] = np.array(int(margin))
        if present is not None:
            extra["present"] = np.asarray(present, dtype=bool)
    stored = probs if probs.dtype == np.uint8 else np.round(np.clip(probs, 0, 1) * 255).astype(np.uint8)   # uint8 = already scaled
    np.savez_compressed(path, ids=np.array(list(ids)), probs=stored,
                        presence=(np.full(len(ids), np.nan, np.float32) if presence is None else presence.astype(np.float32)),
                        mpp=np.array(list(mpp), dtype=np.float32), **extra)


def load_probs(path) -> dict:
    z = np.load(path, allow_pickle=False)
    out = {"ids": [str(i) for i in z["ids"]], "probs": z["probs"], "presence": z["presence"], "mpp": z["mpp"],
           "margin": int(z["margin"]) if "margin" in z.files else 0,
           "present": z["present"] if "present" in z.files else None}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--weights", nargs="*", type=float)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--csv", default="Test.csv")
    ap.add_argument("--img-dir", default="images")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tta", default="d4", choices=sorted(TTA_VIEWS))
    ap.add_argument("--agg", default="mean", choices=["mean", "max", "gmean"])
    ap.add_argument("--folds", help="folds CSV; with --fold, predict only that fold's tiles (validation cache)")
    ap.add_argument("--fold", type=int)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    device = get_device()
    weights = args.weights or [1.0] * len(args.ckpt)
    if len(weights) != len(args.ckpt):
        raise SystemExit("--weights must match --ckpt")
    total, total_pres, ids, mpps = None, None, None, None
    for path, weight in zip(args.ckpt, weights):
        model, cfg = load_checkpoint(path, device)
        rows = load_rows(args.data_dir, args.csv, args.img_dir, cfg["data"]["origin"], cfg["data"]["default_mpp"], labels=False)
        if args.folds and args.fold is not None:
            from .testlike import read_folds
            fold_of = read_folds(args.folds)[0]
            rows = [r for r in rows if fold_of.get(r["id"]) == args.fold]
        loader = DataLoader(RoadDataset(rows, cfg["targets"], train=False), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.workers)
        chunks, pres_chunks, seen = [], [], []
        for b_ids, prob, pres in predict_loader(model, loader, device, args.tta, args.agg, amp=True):
            chunks.append(prob)
            seen.extend(b_ids)
            if pres is not None:
                pres_chunks.append(pres)
        probs = np.concatenate(chunks) * weight
        pres = np.concatenate(pres_chunks) * weight if pres_chunks else None
        if total is None:
            total, total_pres, ids, mpps = probs, pres, seen, [r["mpp"] for r in rows]
        else:
            if seen != ids or probs.shape != total.shape:
                raise SystemExit(f"{path}: outputs do not line up with the first checkpoint")
            total += probs
            total_pres = None if (total_pres is None or pres is None) else total_pres + pres
        print(f"{path}: {len(seen)} tiles, weight {weight}")
        del model
    norm = float(sum(weights))
    save_probs(args.out, ids, total / norm, None if total_pres is None else total_pres / norm, mpps)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
