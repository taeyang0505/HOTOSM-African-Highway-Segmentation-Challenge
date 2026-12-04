"""Experiment: can the per-tile displacement of the labels (relative to the model's centrelines) be predicted from the image?

    python -I tools/exp_offset_regress.py --offsets DATA/eda/oof/offsets_r1.json --probs oof/f*.npz --data-dir DATA/zindi \
        --folds DATA/zindi/folds_spatial.csv

A small ConvNeXt regresses (dx, dy) in metres from the tile (RGB + the model's road-core probability as a fourth
channel). No flips or rotations anywhere, so a displacement tied to an absolute direction can be learned.
Evaluated out-of-fold on the spatial folds: R^2 > 0 means the displacement is (partly) predictable from the image.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.dataset import MEAN, STD  # noqa: E402
from hotroad.infer import get_device, load_probs  # noqa: E402
from hotroad.io import imread_rgb  # noqa: E402
from hotroad.testlike import read_folds  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offsets", required=True)
    ap.add_argument("--probs", nargs="+", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--min-points", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device()
    fits = json.loads(Path(args.offsets).read_text())
    fold, _ = read_folds(args.folds)
    core = {}
    for path in args.probs:
        c = load_probs(path)
        for k, t in enumerate(c["ids"]):
            core[t] = c["probs"][k][-1]
    ids = [t for t, f in fits.items() if f["aniso"] > 0.08 and f["n"] >= args.min_points and t in core]
    y = np.array([fits[t]["o"] for t in ids], dtype=np.float32)
    f = np.array([fold[t] for t in ids])
    x = np.zeros((len(ids), 4, 256, 256), dtype=np.float32)
    for k, t in enumerate(ids):
        img = imread_rgb(Path(args.data_dir) / "images" / f"{t}.png").astype(np.float32) / 255.0
        x[k, :3] = ((img - MEAN) / STD).transpose(2, 0, 1)
        x[k, 3] = core[t].astype(np.float32) / 255.0 * 2.0 - 1.0
    print(f"{len(ids)} tiles with a well-determined shift; sd ({y[:, 0].std():.2f}, {y[:, 1].std():.2f}) m")
    oof = np.zeros_like(y)
    for k in range(5):
        tr, va = np.nonzero(f != k)[0], np.nonzero(f == k)[0]
        model = timm.create_model("convnext_tiny.fb_in22k_ft_in1k", pretrained=True, num_classes=2, in_chans=4, drop_path_rate=0.1).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)
        steps = args.epochs * (len(tr) // 32)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-4, total_steps=steps, pct_start=0.1)
        loss_fn = nn.HuberLoss(delta=1.5)
        xt, yt = torch.from_numpy(x), torch.from_numpy(y)
        for ep in range(args.epochs):
            model.train()
            perm = tr[np.random.permutation(len(tr))]
            for s in range(0, len(perm) - 31, 32):
                b = perm[s:s + 32]
                xb = xt[b].to(device)
                xb = xb + 0.05 * torch.randn(xb.shape[0], 4, 1, 1, device=device)           # mild colour jitter only
                loss = loss_fn(model(xb), yt[b].to(device))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
        model.eval()
        with torch.no_grad():
            for s in range(0, len(va), 64):
                b = va[s:s + 64]
                oof[b] = model(xt[b].to(device)).cpu().numpy()
        r = [np.corrcoef(oof[va, a], y[va, a])[0, 1] for a in (0, 1)]
        print(f"fold {k}: {len(va)} tiles, corr x {r[0]:+.3f}, corr y {r[1]:+.3f}", flush=True)
        del model
    for a, name in enumerate("xy"):
        r2 = 1 - ((y[:, a] - oof[:, a]) ** 2).mean() / ((y[:, a] - y[:, a].mean()) ** 2).mean()
        print(f"{name}: out-of-fold corr {np.corrcoef(oof[:, a], y[:, a])[0, 1]:+.3f}, R^2 {r2:+.3f}, predicted sd {oof[:, a].std():.2f} m")
    np.save(Path(args.offsets).with_name("offset_regress_oof.npy"), np.column_stack([oof, y]))


if __name__ == "__main__":
    main()
