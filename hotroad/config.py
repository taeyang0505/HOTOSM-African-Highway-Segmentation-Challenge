"""YAML configuration with defaults. A run's config is whatever the YAML overrides here."""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Dict

import yaml

DEFAULTS: Dict[str, Any] = {
    "seed": 42,
    "out_dir": "runs/base",
    "workers": 6,
    "size": 256,
    "data": {
        "dir": "data/zindi",          # folder with Train.csv, Test.csv, SampleSubmission.csv, images/
        "train_csv": "Train.csv",
        "img_dir": "images",
        "origin": "corner",           # "corner": (0,0) is the tile's top-left corner; "center": pixel centre
        "default_mpp": 0.28,
        "folds": None,                # CSV with columns ID, fold (see tools/make_folds.py)
        "fold": 0,
        "val_frac": 0.1,              # used only when no folds file is given
        "extra": [],                  # extra training sets: [{dir, csv, img_dir, origin, repeat, layout}]; csv may carry a `weight` column
        "extra_frac": 0.0,            # > 0: every epoch holds all competition tiles + extra tiles drawn by weight, extras = this share
        "layout": None,               # layout.csv (tools/eda_layout.py); with aug.mosaic_prob > 0: neighbourhood mosaics
        "train_labels": None,         # CSV with refined geometry for the TRAINING tiles (tools/align_labels.py); validation keeps Train.csv
    },
    # one output channel per entry; widths in metres are converted with each tile's metres-per-pixel
    # after the road bands, junction channels may follow: {"kind": "junction", "r_m": 2.5} (discs at the label's junctions)
    "targets": [{"w_m": 3.0, "min_px": 4}, {"w_m": 1.5, "min_px": 3}],
    "aug": {},                        # overrides for hotroad.dataset.DEFAULT_AUG
    "model": {
        "encoder": "convnext_tiny.fb_in22k_ft_in1k",
        "pretrained": True,
        "dec_channels": [256, 128, 64, 48, 32],
        "in_scale": 1.0,
        "center": "dblock",
        "drop_path": 0.1,
        "presence": True,
    },
    "loss": {"w_bce": 1.0, "w_dice": 1.0, "w_cldice": 0.0, "w_presence": 0.2, "pos_weight": 1.0},
    "optim": {
        "epochs": 40,
        "batch_size": 16,
        "lr": 3.0e-4,
        "encoder_lr_mult": 0.5,
        "layer_decay": 1.0,           # < 1: layer-wise lr decay inside the encoder (ViT-type encoders: 0.75-0.9)
        "no_decay_1d": False,         # True: no weight decay on biases, norms, layer scale, position embeddings
        "wd": 1.0e-4,
        "warmup_steps": 300,
        "ema": 0.999,
        "grad_clip": 3.0,
        "amp": True,
    },
    "eval": {
        "every": 1,                   # run the full proxy score every N epochs (and on the last one)
        "tta": "none",
        "workers": 0,                 # processes for post-processing + scoring
        "post": {},                   # overrides for hotroad.postprocess.PostCfg
        "score": {},                  # overrides for hotroad.metrics.ScoreCfg
    },
}


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _expand(node):
    """Environment variables in string values, so one config works on the Mac, a pod and Kaggle:
    ${HOTROAD_DATA} is the data root (default ~/대회_data/HOTOSM)."""
    if isinstance(node, dict):
        return {k: _expand(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_expand(v) for v in node]
    if isinstance(node, str) and "$" in node:
        os.environ.setdefault("HOTROAD_DATA", str(Path.home() / "대회_data" / "HOTOSM"))
        return os.path.expandvars(node)
    return node


def load_config(path=None, overrides: dict = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with Path(path).open(encoding="utf-8") as fh:
            cfg = deep_merge(cfg, yaml.safe_load(fh) or {})
    if overrides:
        cfg = deep_merge(cfg, overrides)
    cfg = _expand(cfg)
    for key in ("lr", "wd", "ema", "encoder_lr_mult", "grad_clip", "layer_decay"):
        cfg["optim"][key] = float(cfg["optim"][key])
    return cfg


def save_config(cfg: dict, path) -> None:
    with Path(path).open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False, allow_unicode=True)
