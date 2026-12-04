#!/usr/bin/env python3
"""One-minute check of a fresh pod before the queue starts: data, data loading, one model on the GPU,
post-processing and the scorer. It also measures the two rates the duration estimates in
pod/wave1.yaml rest on and prints the factor to scale them by.

    python pod/selfcheck.py                      # on the pod, from /workspace/hotosm/code
    python pod/selfcheck.py --device cpu --quick --data ~/대회_data/HOTOSM    # anywhere, slow parts cut short

Exit code 0 only if every check passed.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# what pod/wave1.yaml assumes for its est_min column
ASSUMED_LOADER_MS = 15.1 * 1.7        # one 256-px mosaic sample on one pod CPU
ASSUMED_TRAIN_IMG_S = 5796 / 10.7     # ConvNeXt-tiny, 256 px, batch 16, one RTX 4090


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("POD_ROOT", "/workspace/hotosm"))
    ap.add_argument("--data", help="folder holding zindi/ and eda/ (default <root>/data)")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--quick", action="store_true", help="fewer samples and steps (for a machine without a GPU)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    data = Path(args.data).expanduser() if args.data else Path(args.root) / "data"
    zindi, layout_csv = data / "zindi", data / "eda" / "layout.csv"
    failures = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        print(f"{'ok  ' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}", flush=True)
        if not ok:
            failures.append(name)

    import cv2
    import numpy as np
    import torch
    cv2.setNumThreads(1)
    from hotroad.config import load_config
    from hotroad.dataset import Neighbourhood, RoadDataset, load_rows
    from hotroad.losses import RoadLoss
    from hotroad.metrics import ScoreCfg, score_dataset
    from hotroad.model import build_model
    from hotroad.postprocess import PostCfg, probs_to_lines
    from hotroad.raster import band_targets, half_widths_px
    from hotroad.testlike import read_layout
    from hotroad.train import split_rows

    # --- 1. data ----------------------------------------------------------
    cfg = load_config(ROOT / "configs" / "w1" / "base.yaml",
                      {"data": {"dir": str(zindi), "folds": str(zindi / "folds_spatial.csv"), "layout": str(layout_csv)}})
    d = cfg["data"]
    for name in ("Train.csv", "Test.csv", "SampleSubmission.csv", "folds_spatial.csv", "Train_aligned.csv"):
        check(f"data file {name}", (zindi / name).is_file())
    check("data file eda/layout.csv", layout_csv.is_file())
    n_png = sum(1 for _ in (zindi / "images").glob("*.png")) if (zindi / "images").is_dir() else 0
    check("tiles", n_png == 11794, f"{n_png} PNG files (expected 11794)")
    if failures:
        print("data is incomplete: run pod/sync.sh on the Mac")
        return 1
    rows = load_rows(d["dir"], d["train_csv"], d["img_dir"], d["origin"], d["default_mpp"], source="zindi")
    train_rows, val_rows = split_rows(rows, d, cfg["seed"])
    check("split", len(rows) == 7246 and len(val_rows) > 1000, f"{len(train_rows)} training and {len(val_rows)} validation tiles in fold {d['fold']}")
    layout = read_layout(d["layout"])
    mosaic = Neighbourhood(train_rows, layout, ring=1, size=256)
    check("layout", len(mosaic.pos) > 0.9 * len(train_rows), f"{len(mosaic.pos)} of {len(train_rows)} training tiles have a position")

    # --- 2. data loading ---------------------------------------------------
    ds = RoadDataset(train_rows, cfg["targets"], cfg["size"], train=True, aug=cfg["aug"], mosaic=mosaic)
    torch.manual_seed(0)
    n = 30 if args.quick else 150
    for i in range(10):
        ds[i]
    t0 = time.perf_counter()
    for i in range(10, 10 + n):
        sample = ds[i]
    loader_ms = (time.perf_counter() - t0) / n * 1000
    check("training sample", tuple(sample["x"].shape) == (3, 256, 256) and tuple(sample["y"].shape) == (2, 256, 256),
          f"{loader_ms:.1f} ms per 256-px mosaic sample on one CPU (the estimates assume {ASSUMED_LOADER_MS:.0f} ms)")
    from torch.utils.data import DataLoader
    try:
        loader = DataLoader(ds, batch_size=16, shuffle=True, num_workers=args.workers, drop_last=True)
        it = iter(loader)
        batch = None
        for _ in range(3 if args.quick else 12):
            batch = next(it)
        del it
        check(f"DataLoader with {args.workers} workers (shared memory)", batch["x"].shape == (16, 3, 256, 256))
    except Exception as exc:                                    # typically a tiny /dev/shm
        check(f"DataLoader with {args.workers} workers (shared memory)", False, repr(exc)[:200])
        return 1

    # --- 3. model on the device --------------------------------------------
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu")
    model = build_model({**cfg["model"], "pretrained": False, "out_channels": len(cfg["targets"])}).to(device)
    criterion = RoadLoss(**cfg["loss"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    use_amp = device.type == "cuda"
    amp_dtype = torch.float16
    if use_amp:
        try:
            native = torch.cuda.is_bf16_supported(including_emulation=False)
        except TypeError:
            native = torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if native else torch.float16
    scaler = torch.amp.GradScaler(enabled=use_amp and amp_dtype == torch.float16)
    batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
    steps, warm = (2, 0) if args.quick else (40, 8)
    model.train()
    finite = True
    t0 = time.perf_counter()
    for step in range(steps):
        if step == warm:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(batch["x"])
        loss, _ = criterion(out, batch)
        finite = finite and bool(torch.isfinite(loss))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    if device.type == "cuda":
        torch.cuda.synchronize()
    img_s = (steps - warm) * 16 / (time.perf_counter() - t0)
    check(f"training steps on {device} ({amp_dtype if use_amp else 'no AMP'})", finite,
          f"{img_s:.0f} tiles/s for ConvNeXt-tiny at 256 px, batch 16 (the estimates assume {ASSUMED_TRAIN_IMG_S:.0f} on an RTX 4090)")
    model.eval()
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        out = model(torch.zeros(1 if args.quick else 8, 3, 512, 512, device=device))
    check("512-px context window forward", out["logits"].shape[-2:] == (512, 512))
    if device.type == "cuda":
        print(f"     peak GPU memory in this check: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)

    # --- 4. post-processing and the scorer ----------------------------------
    picked = [r for r in val_rows if r["lines"]][: (12 if args.quick else 60)]
    probs = {r["id"]: band_targets(r["lines"], 256, 256, half_widths_px(cfg["targets"], r["mpp"]), ss=4) for r in picked}
    mpps = {r["id"]: r["mpp"] for r in picked}
    refs = {r["id"]: r["lines"] for r in picked}
    import yaml
    post = PostCfg.from_dict(yaml.safe_load((ROOT / "configs" / "post_v2.yaml").read_text()))
    post.city_shift_m = {}                                      # the label bands are not shifted
    lines = probs_to_lines(probs, mpps, post, workers=0)
    for profile in ("raster", "lb"):
        s = score_dataset(lines, refs, mpps, cfg=ScoreCfg(profile=profile), workers=0)
        exact = score_dataset(refs, refs, mpps, cfg=ScoreCfg(profile=profile), workers=0)
        check(f"scorer profile {profile}", exact["score"] > 0.999 and s["score"] > 0.9,
              f"labels against themselves {exact['score']:.3f}; lines recovered from the label bands {s['score']:.3f}")

    # --- 5. what it means for the estimates ---------------------------------
    cpu_factor = loader_ms / ASSUMED_LOADER_MS
    print(f"\ndata loading is {cpu_factor:.2f}x the assumed cost per sample", end="")
    if device.type == "cuda":
        gpu_factor = ASSUMED_TRAIN_IMG_S / img_s
        print(f"; the GPU is {1 / gpu_factor:.2f}x the assumed speed")
        print(f"-> scale est_min of loader-bound jobs (256-px tiny) by about {cpu_factor:.1f} and of GPU-bound jobs "
              f"(ctx512, ctx768, s20, cbase, clarge) by about {gpu_factor:.1f}; pod/queue.py prints the workers it gives each job")
    else:
        print(" (no GPU measured)")
    print("\nSELF-CHECK " + ("PASSED" if not failures else f"FAILED: {failures}"))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
