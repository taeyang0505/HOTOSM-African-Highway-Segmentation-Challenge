"""Training loop.

    python -m hotroad.train --cfg configs/base.yaml [--fold 0] [--out runs/x] [--resume ckpt.pt]

AdamW, warm-up + cosine schedule, EMA weights, AMP on CUDA. Every `eval.every` epochs the
EMA model is scored on the validation tiles with the same post-processing and the same
(local) metric as the leaderboard, and the best checkpoint is chosen on that score -
not on mask Dice, which says little about centreline position or connectivity.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import load_config, save_config
from .dataset import MixSampler, Neighbourhood, RoadDataset, load_rows
from .infer import get_device, predict_loader, save_probs
from .losses import RoadLoss
from .metrics import ScoreCfg, score_dataset
from .model import build_model
from .postprocess import PostCfg, probs_to_lines


class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.m = copy.deepcopy(model).eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        decay = min(self.decay, (1 + step) / (10 + step))     # fast start, then the configured decay
        for e, p in zip(self.m.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(decay).add_(p.detach(), alpha=1 - decay)
            else:
                e.copy_(p)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def split_rows(rows: List[dict], data_cfg: dict, seed: int) -> Tuple[List[dict], List[dict]]:
    """Validation = the configured fold of the folds file, or a seeded random sample."""
    if data_cfg.get("folds"):
        with Path(data_cfg["folds"]).open(encoding="utf-8-sig", newline="") as fh:
            fold_of = {r["ID"]: int(r["fold"]) for r in csv.DictReader(fh)}
        missing = [r["id"] for r in rows if r["id"] not in fold_of]
        if missing:
            raise SystemExit(f"{len(missing)} tiles have no fold, e.g. {missing[:3]}")
        k = int(data_cfg["fold"])
        if k < 0:                                              # train on everything
            return rows, []
        return [r for r in rows if fold_of[r["id"]] != k], [r for r in rows if fold_of[r["id"]] == k]
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    n_val = max(1, int(round(len(rows) * float(data_cfg["val_frac"]))))
    val_idx = set(order[:n_val])
    return [r for i, r in enumerate(rows) if i not in val_idx], [r for i, r in enumerate(rows) if i in val_idx]


@torch.no_grad()
def evaluate(model, loader, rows: List[dict], device, cfg: dict, full: bool = True):
    """Returns (metrics, cache) where cache holds ids / probs / presence / mpp of the validation tiles."""
    ids, probs, pres = [], [], []
    for b_ids, p, q in predict_loader(model, loader, device, cfg["eval"]["tta"], amp=cfg["optim"]["amp"]):
        ids.extend(b_ids)
        probs.append(p)
        if q is not None:
            pres.append(q)
    probs = np.concatenate(probs)
    presence = np.concatenate(pres) if pres else None
    by_id = {r["id"]: r for r in rows}
    mpps = {i: by_id[i]["mpp"] for i in ids}
    cache = {"ids": ids, "probs": probs, "presence": presence, "mpp": [mpps[i] for i in ids]}
    metrics: Dict[str, float] = {}
    if presence is not None:
        truth = np.array([len(by_id[i]["lines"]) > 0 for i in ids])
        metrics["presence_acc"] = float(((presence > 0.5) == truth).mean())
    if full:
        post = PostCfg.from_dict(cfg["eval"]["post"])
        score_cfg = ScoreCfg(**cfg["eval"]["score"])
        sizes = {i: probs[k].shape[-2:] for k, i in enumerate(ids)}
        pres_map = None if presence is None else {i: float(presence[k]) for k, i in enumerate(ids)}
        lines = probs_to_lines({i: probs[k] for k, i in enumerate(ids)}, mpps, post,
                               workers=cfg["eval"]["workers"], presence=pres_map)
        refs = {i: by_id[i]["lines"] for i in ids}
        metrics.update(score_dataset(lines, refs, mpps, sizes=sizes, cfg=score_cfg, workers=cfg["eval"]["workers"]))
    return metrics, cache


def param_groups(model, o: dict) -> list:
    """Optimizer groups. Default (layer_decay 1, no_decay_1d false): encoder at lr * encoder_lr_mult, the rest at lr,
    weight decay on everything - the recipe the ConvNeXt runs were made with.

    layer_decay < 1 (the standard for fine-tuning ViT-type encoders): the encoder's last block trains at
    lr * encoder_lr_mult and every earlier block at layer_decay times the rate of the next one; embeddings count as
    the block before the first. no_decay_1d: biases, norm weights, layer-scale and position embeddings get no weight decay."""
    import re
    decay = float(o.get("layer_decay", 1.0))
    no_wd = bool(o.get("no_decay_1d", False))
    names = [n for n, _ in model.named_parameters() if n.startswith("encoder.")]
    index = {}
    for n in names:
        m = re.search(r"\.stages[._](\d+)\.blocks\.(\d+)\.", n) or re.search(r"\.blocks\.(\d+)\.", n)
        index[n] = None if m is None else tuple(int(g) for g in m.groups())
    order = sorted({v for v in index.values() if v is not None})
    rank = {v: k for k, v in enumerate(order)}
    depth = len(order)
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("encoder.") and o.get("pyramid_head_lr", False) and re.match(r"encoder\.(up2|up4|down2)\.", n):
            lr = o["lr"]                                     # ViTPyramid's new (randomly initialised) layers: decoder rate
        elif n.startswith("encoder."):
            lr = o["lr"] * o["encoder_lr_mult"]
            if decay < 1.0 and depth:
                if index[n] is not None:
                    k = rank[index[n]]
                elif re.search(r"(patch_embed|pos_embed|cls_token|reg_token|stem)", n):
                    k = -1                                   # before the first block
                else:
                    k = depth - 1                            # necks, final norms, pyramid layers: full encoder rate
                lr *= decay ** (depth - 1 - k)
        else:
            lr = o["lr"]
        wd = 0.0 if no_wd and (p.ndim <= 1 or n.endswith((".bias", "pos_embed", "gamma")) or "pos_embed" in n) else float(o["wd"])
        groups.setdefault((lr, wd), []).append(p)
    out = [{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in sorted(groups.items(), key=lambda kv: kv[0][0])]
    if decay < 1.0 or no_wd:
        lrs = sorted({g["lr"] for g in out})
        print(f"optimizer: {len(out)} groups, lr {lrs[0]:.2e} .. {lrs[-1]:.2e}, encoder blocks {depth}, layer decay {decay}, "
              f"no-decay params {sum(p.numel() for g in out if g['weight_decay'] == 0 for p in g['params'])}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--fold", type=int)
    ap.add_argument("--out")
    ap.add_argument("--data-dir")
    ap.add_argument("--folds", help="folds CSV (overrides data.folds, e.g. on Kaggle)")
    ap.add_argument("--layout", help="layout CSV (overrides data.layout, e.g. on Kaggle)")
    ap.add_argument("--train-labels", help="refined training labels CSV (overrides data.train_labels)")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--resume", default="", help="initialise weights from a checkpoint (fine-tuning)")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (smoke tests)")
    args = ap.parse_args()

    over: dict = {}
    if args.fold is not None:
        over.setdefault("data", {})["fold"] = args.fold
    if args.data_dir:
        over.setdefault("data", {})["dir"] = args.data_dir
    if args.folds:
        over.setdefault("data", {})["folds"] = args.folds
    if args.layout:
        over.setdefault("data", {})["layout"] = args.layout
    if args.train_labels:
        over.setdefault("data", {})["train_labels"] = args.train_labels
    if args.out:
        over["out_dir"] = args.out
    if args.workers is not None:
        over["workers"] = args.workers
        over.setdefault("eval", {})["workers"] = args.workers
    if args.batch_size:
        over.setdefault("optim", {})["batch_size"] = args.batch_size
    if args.epochs:
        over.setdefault("optim", {})["epochs"] = args.epochs
    cfg = load_config(args.cfg, over)
    seed_all(cfg["seed"])
    device = get_device()
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out_dir / "config.yaml")

    d = cfg["data"]
    rows = load_rows(d["dir"], d["train_csv"], d["img_dir"], d["origin"], d["default_mpp"], source="zindi")
    train_rows, val_rows = split_rows(rows, d, cfg["seed"])
    if d.get("train_labels"):
        # refined geometry for the training tiles only: validation is scored against the original labels
        from .io import parse_lines, read_rows
        refined = {r["ID"]: parse_lines(r.get("geometry"), d["origin"]) for r in read_rows(d["train_labels"], ("ID",))}
        train_rows = [{**r, "lines": refined[r["id"]]} if r["id"] in refined else r for r in train_rows]
        print(f"training labels from {d['train_labels']} for {sum(1 for r in train_rows if r['id'] in refined)} tiles")
    ign_csv = (cfg.get("aux") or {}).get("ignore_csv")
    if ign_csv:
        # roads the out-of-fold model draws where the label has none (tools/find_unlabelled_roads.py), training tiles only
        from .io import parse_lines, read_rows
        ign = {r["ID"]: parse_lines(r.get("geometry"), d["origin"]) for r in read_rows(ign_csv, ("ID",))}
        train_rows = [{**r, "ign_lines": ign.get(r["id"], [])} for r in train_rows]
        print(f"unlabelled-road zones from {ign_csv} for {sum(1 for r in train_rows if r['ign_lines'])} tiles")
    use_mosaic = bool(d.get("layout")) and float((cfg.get("aug") or {}).get("mosaic_prob", 0.0)) > 0
    layout = {}
    if use_mosaic:
        from .testlike import read_layout
        layout = read_layout(d["layout"])
    frac = float(d.get("extra_frac", 0.0))
    ext_rows: List[dict] = []
    for extra in d.get("extra") or []:
        more = load_rows(extra["dir"], extra.get("csv", "Train.csv"), extra.get("img_dir", "images"),
                         extra.get("origin", "corner"), extra.get("default_mpp", d["default_mpp"]),
                         source=extra.get("name", Path(extra["dir"]).name))
        if use_mosaic and extra.get("layout"):
            layout.update(read_layout(extra["layout"]))
        if frac > 0:
            ext_rows += more
        else:
            train_rows = train_rows + more * int(extra.get("repeat", 1))
    n_main = len(train_rows)
    train_rows = train_rows + ext_rows
    mosaic = None
    if use_mosaic:
        # training tiles only; ring = tiles of surroundings on each side (2 for 512-px training windows)
        mosaic = Neighbourhood(train_rows, layout, ring=int(cfg["aug"].get("mosaic_ring", 1)), size=256)
        print(f"mosaic source: {len(mosaic.pos)} of {len(train_rows)} training tiles have a known position")
    print(f"device {device} | train {n_main} tiles" + (f" + {len(ext_rows)} extra ({100 * frac:.0f}% of every epoch)" if ext_rows else "")
          + f" | val {len(val_rows)} tiles | out {out_dir}")

    o = cfg["optim"]
    gen = torch.Generator()
    gen.manual_seed(cfg["seed"])
    train_ds = RoadDataset(train_rows, cfg["targets"], cfg["size"], train=True, aug=cfg["aug"], mosaic=mosaic,
                           aux=cfg.get("aux"))
    workers = int(cfg["workers"])
    sampler = None
    if ext_rows:
        mix_gen = torch.Generator()
        mix_gen.manual_seed(cfg["seed"] + 1)
        sampler = MixSampler(n_main, [r.get("weight", 1.0) for r in ext_rows], frac, mix_gen)
    train_loader = DataLoader(train_ds, batch_size=o["batch_size"], shuffle=sampler is None, sampler=sampler, drop_last=True,
                              num_workers=workers, persistent_workers=workers > 0,
                              pin_memory=device.type == "cuda", generator=gen)
    val_loader = None
    if val_rows:
        val_loader = DataLoader(RoadDataset(val_rows, cfg["targets"], train=False), batch_size=o["batch_size"] * 2,
                                shuffle=False, num_workers=min(workers, 4))

    model = build_model({**cfg["model"], "out_channels": len(cfg["targets"]),
                         "orient_bins": int((cfg.get("aux") or {}).get("orient_bins", 0))}).to(device)
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(state.get("model", state), strict=False)
        print(f"resumed from {args.resume} (missing {len(missing)}, unexpected {len(unexpected)})")
    ema = EMA(model, o["ema"])
    criterion = RoadLoss(**cfg["loss"]).to(device)
    opt = torch.optim.AdamW(param_groups(model, o), weight_decay=o["wd"])
    epochs = int(o["epochs"])
    total_steps = max(1, epochs * len(train_loader))
    warm = max(1, min(int(o["warmup_steps"]), total_steps // 5))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1.0 + math.cos(math.pi * min(s, total_steps) / total_steps)))
    use_amp = device.type == "cuda" and bool(o["amp"])
    amp_dtype = torch.float16
    if use_amp:
        # bf16 only where the GPU supports it natively (not on a T4 or P100, where it is emulated and slow)
        try:
            native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        except TypeError:
            native_bf16 = torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if native_bf16 else torch.float16
        print(f"AMP dtype: {amp_dtype}")
    scaler = torch.amp.GradScaler(enabled=use_amp and amp_dtype == torch.float16)

    log = (out_dir / "log.jsonl").open("a", encoding="utf-8")
    best, best_epoch, step, bad_steps = -1.0, -1, 0, 0
    for epoch in range(epochs):
        model.train()
        t0 = time.time()
        sums: Dict[str, float] = {}
        count = 0
        for batch in train_loader:
            batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(batch["x"])
            loss, parts = criterion(out, batch)
            if not torch.isfinite(loss):                       # e.g. an fp16 overflow: skip the step, keep going
                bad_steps += 1
                opt.zero_grad(set_to_none=True)
                if bad_steps in (1, 10, 100):
                    print(f"WARNING: non-finite loss, step skipped ({bad_steps} so far)", flush=True)
                if bad_steps > 200:
                    raise SystemExit("too many non-finite losses; turn AMP off (optim.amp: false)")
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), o["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update(model, step)
            step += 1
            count += 1
            sums["loss"] = sums.get("loss", 0.0) + float(loss.detach())
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v
            if args.max_steps and step >= args.max_steps:
                break
        record = {"epoch": epoch, "step": step, "lr": opt.param_groups[-1]["lr"],
                  **{f"train_{k}": v / max(count, 1) for k, v in sums.items()}}
        last = epoch == epochs - 1 or bool(args.max_steps and step >= args.max_steps)
        ckpt = {"model": ema.m.state_dict(), "cfg": cfg, "epoch": epoch}
        if val_loader is not None:
            full = last or (epoch + 1) % int(cfg["eval"]["every"]) == 0
            metrics, cache = evaluate(ema.m, val_loader, val_rows, device, cfg, full=full)
            record.update({f"val_{k}": v for k, v in metrics.items()})
            if full and metrics["score"] > best:
                best, best_epoch = metrics["score"], epoch
                torch.save({**ckpt, "val": metrics}, out_dir / "best.pt")
                save_probs(out_dir / "val_probs.npz", cache["ids"], cache["probs"], cache["presence"], cache["mpp"])
                (out_dir / "best_val.json").write_text(json.dumps({"epoch": epoch, **metrics}, indent=2))
        torch.save(ckpt, out_dir / "last.pt")
        record["seconds"] = round(time.time() - t0, 1)
        log.write(json.dumps(record) + "\n")
        log.flush()
        shown = " ".join(f"{k}={v:.4f}" for k, v in record.items()
                         if isinstance(v, float) and k not in ("lr", "seconds"))
        print(f"[ep {epoch:03d}] {shown} ({record['seconds']}s)", flush=True)
        if last:
            break
    if val_loader is not None:
        print(f"best proxy score {best:.4f} at epoch {best_epoch}")
    log.close()


if __name__ == "__main__":
    main()
