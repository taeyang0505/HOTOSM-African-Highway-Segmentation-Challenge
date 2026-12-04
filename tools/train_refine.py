"""Train the second-stage connectivity refiner (hotroad/refine.py) on out-of-fold context caches, and apply it.

Cross-validated training (refiner for fold K learns from the other folds' tiles, then refines fold K):

    python tools/train_refine.py --oof runs/oof_r1_ctxp/f0.npz ... f4.npz --data-dir DATA/zindi --labels DATA/zindi/Train_aligned_field.csv \
        --layout DATA/eda/layout.csv --folds DATA/zindi/folds_spatial.csv --fold 0 --out runs/refine/f0

  writes refine.pt and refined_val.npz (fold-K tiles of the OOF caches, refined), plus --apply caches refined
  (e.g. another model's fold-K cache, or the test cache with --apply-csv Test.csv).
Every refined cache keeps the input's margin, neighbour table and presence, so tools/lb_estimate.py and
tools/make_submission.py read it like any other.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.config import DEFAULTS  # noqa: E402
from hotroad.dataset import Neighbourhood, load_rows  # noqa: E402
from hotroad.infer import get_device, load_probs, save_probs  # noqa: E402
from hotroad.io import parse_lines, read_rows  # noqa: E402
from hotroad.refine import RefineData, RefineNet, refine_loss  # noqa: E402
from hotroad.testlike import read_folds, read_layout  # noqa: E402


def read_cache(paths):
    probs, mpp, pres, present, margin = {}, {}, {}, {}, None
    for path in paths:
        c = load_probs(path)
        margin = c["margin"] if margin is None else margin
        if c["margin"] != margin:
            raise SystemExit(f"{path}: margin {c['margin']} differs from {margin}")
        for i, t in enumerate(c["ids"]):
            p = c["probs"][i]
            probs[t] = p if p.dtype == np.uint8 else np.round(np.clip(p, 0, 1) * 255).astype(np.uint8)
            mpp[t] = float(c["mpp"][i])
            pres[t] = float(c["presence"][i])
            if c["present"] is not None:
                present[t] = c["present"][i]
    return probs, mpp, pres, present, margin


@torch.no_grad()
def refine_cache(models, ids, probs, mpp, pres, present, margin, nb, targets, device, out, batch=8):
    ds = RefineData(ids, probs, mpp, nb, margin, targets, train=False, present=present)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False, num_workers=4)
    out_probs = []
    for p, img, _, _ in dl:
        p, img = p.to(device), img.to(device)
        logit = None
        for m in models:
            for k in range(2):                              # flip TTA
                pp, ii = (p, img) if k == 0 else (p.flip(-1), img.flip(-1))
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    y = m(pp, ii).float()
                y = y if k == 0 else y.flip(-1)
                logit = y if logit is None else logit + y
        q = torch.sigmoid(logit / (2 * len(models))).cpu().numpy()
        out_probs.append(np.round(np.clip(q, 0, 1) * 255).astype(np.uint8))
    arr = np.concatenate(out_probs)
    has_present = all(t in present for t in ids)
    save_probs(out, list(ids), arr, np.array([pres[t] for t in ids], np.float32), [mpp[t] for t in ids], margin=margin,
               present=np.stack([present[t] for t in ids]) if has_present else None)
    print(f"saved {out}: {len(ids)} tiles", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", nargs="+", required=True, help="out-of-fold context caches (training material)")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--labels", help="CSV with the training geometry (default Train.csv)")
    ap.add_argument("--layout", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--fold", type=int, default=-1, help="validation fold; -1 trains on every tile")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--encoder", default="resnet34.a1_in1k")
    ap.add_argument("--no-image", action="store_true")
    ap.add_argument("--gap-prob", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--ckpt", nargs="*", default=[], help="skip training: refiners to apply")
    ap.add_argument("--apply", nargs="*", default=[], help="extra caches to refine (written next to --out as refined_<name>)")
    ap.add_argument("--apply-csv", default="Train.csv", help="split of the --apply caches (Train.csv or Test.csv)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = get_device()
    targets = DEFAULTS["targets"] if False else [{"w_m": 6.0}, {"w_m": 2.0}]

    rows = load_rows(args.data_dir, "Train.csv", "images", "corner", 0.2953, source="zindi")
    if args.labels:
        refined = {r["ID"]: parse_lines(r.get("geometry")) for r in read_rows(args.labels, ("ID",))}
        rows = [{**r, "lines": refined.get(r["id"], r["lines"])} for r in rows]
    nb = Neighbourhood(rows, read_layout(args.layout, "train"), ring=1, size=256)
    for r in rows:                                          # tiles without a layout position still need their image
        nb.rows.setdefault(r["id"], r)
    fold_of = read_folds(args.folds)[0]
    probs, mpp, pres, present, margin = read_cache(args.oof)
    val = sorted(t for t in probs if fold_of.get(t) == args.fold)
    train = sorted(t for t in probs if fold_of.get(t) != args.fold)

    models = []
    if args.ckpt:
        for path in args.ckpt:
            state = torch.load(path, map_location="cpu", weights_only=False)
            m = RefineNet(channels=2, encoder=state["encoder"], pretrained=False, use_image=state["use_image"])
            m.load_state_dict(state["model"])
            models.append(m.to(device).eval())
    else:
        model = RefineNet(channels=2, encoder=args.encoder, pretrained=True, use_image=not args.no_image).to(device)
        ds = RefineData(train, probs, mpp, nb, margin, targets, train=True, present=present, gap_prob=args.gap_prob, seed=args.seed)
        dl = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=args.workers,
                                         persistent_workers=args.workers > 0)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        total = max(1, args.epochs * len(dl))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        step = 0
        print(f"device {device} | train {len(train)} tiles | refine fold {args.fold} ({len(val)} tiles) | margin {margin}", flush=True)
        for epoch in range(args.epochs):
            ds.epoch = epoch
            model.train()
            t0, run = time.time(), 0.0
            for k, (p, img, y, wgt) in enumerate(dl):
                p, img, y, wgt = p.to(device), img.to(device), y.to(device), wgt.to(device)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    logit = model(p, img)
                loss = refine_loss(logit.float(), y, wgt)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                run += float(loss)
                step += 1
                if args.max_steps and step >= args.max_steps:
                    break
            print(f"[ep {epoch:03d}] loss={run / max(1, k + 1):.4f} ({time.time() - t0:.0f}s)", flush=True)
            if args.max_steps and step >= args.max_steps:
                break
        torch.save({"model": model.state_dict(), "encoder": args.encoder, "use_image": not args.no_image}, out / "refine.pt")
        models = [model.eval()]

    if val:
        refine_cache(models, val, probs, mpp, pres, present, margin, nb, targets, device, out / "refined_val.npz")
    for path in args.apply:
        a_probs, a_mpp, a_pres, a_present, a_margin = read_cache([path])
        if args.apply_csv == "Test.csv":
            t_rows = load_rows(args.data_dir, "Test.csv", "images", "corner", 0.2953, labels=False)
            t_nb = Neighbourhood(t_rows, read_layout(args.layout, "test"), ring=1, size=256)
            for r in t_rows:
                t_nb.rows.setdefault(r["id"], r)
            ids, use_nb = sorted(a_probs), t_nb
        else:
            ids = sorted(t for t in a_probs if args.fold < 0 or fold_of.get(t) == args.fold)
            use_nb = nb
        refine_cache(models, ids, a_probs, a_mpp, a_pres, a_present, a_margin, use_nb, targets, device,
                     out / f"refined_{Path(path).stem}.npz")


if __name__ == "__main__":
    main()
