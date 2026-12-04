"""Second-stage connectivity refinement: (road probability + image) -> corrected road probability.

The first-stage models leave gaps where a road is occluded or faint, and stubs where they guess. A refiner
sees the whole probability map at once (with the 64-px neighbour margin the context caches keep), so it can
learn which gaps OSM closes and which dead ends it keeps. Idea after Batra et al., CVPR 2019 ("Improved road
connectivity by joint learning of orientation and segmentation"): train a second network to repair corrupted
road maps. Here the corrupted maps are real out-of-fold predictions, plus synthetic gaps cut into them.

The network predicts a correction on top of the input logit (residual), so an untrained refiner is the identity.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dataset import MEAN, STD, Neighbourhood
from .raster import band_targets, half_widths_px

EPS = 1e-3


class _Up(nn.Module):
    def __init__(self, cin: int, cskip: int, cout: int):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                                  nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], 1))


class RefineNet(nn.Module):
    """U-Net on [road probabilities (C), RGB (3)]; returns refined logits (C channels)."""

    def __init__(self, channels: int = 2, encoder: str = "resnet34.a1_in1k", pretrained: bool = True, use_image: bool = True):
        super().__init__()
        self.channels, self.use_image = channels, use_image
        cin = channels + (3 if use_image else 0)
        self.encoder = timm.create_model(encoder, features_only=True, pretrained=pretrained, in_chans=cin)
        chs = self.encoder.feature_info.channels()
        dec = [256, 128, 64, 48, 32][: len(chs)]
        self.ups = nn.ModuleList()
        prev = chs[-1]
        for k in range(len(chs) - 2, -1, -1):
            out = dec[len(chs) - 2 - k]
            self.ups.append(_Up(prev, chs[k], out))
            prev = out
        self.full = _Up(prev, cin, 32)
        self.head = nn.Conv2d(32, channels, 1)
        nn.init.zeros_(self.head.weight)                     # start as the identity: correction 0
        nn.init.zeros_(self.head.bias)

    def forward(self, prob: torch.Tensor, image: Optional[torch.Tensor] = None) -> torch.Tensor:
        h, w = prob.shape[-2:]
        x = prob if not self.use_image else torch.cat([prob, image], 1)
        ph, pw = (-h) % 32, (-w) % 32
        xp = F.pad(x, (0, pw, 0, ph), mode="replicate") if (ph or pw) else x
        feats = self.encoder(xp)
        y = feats[-1]
        for up, skip in zip(self.ups, feats[-2::-1]):
            y = up(y, skip)
        y = self.full(y, xp)[..., :h, :w]
        base = torch.logit(prob.clamp(EPS, 1 - EPS))
        return base + self.head(y)


def window_image(nb: Neighbourhood, tile: str, margin: int, present: Optional[np.ndarray] = None, size: int = 256):
    """Image, lines and valid mask of the tile plus `margin` px of its neighbours.

    present (3, 3) bool: only those neighbour cells are shown - the ones the cached prediction saw (a validation
    tile's context holds tiles of its own fold only), so neither the image nor the targets reach other tiles."""
    side = size + 2 * margin
    img = np.zeros((side, side, 3), np.uint8)
    valid = np.zeros((side, side), np.uint8)
    lines = []
    if tile not in nb.pos:
        cells = [(0, 0, tile)]
    else:
        comp, x0, y0 = nb.pos[tile]
        cells = [(dx, dy, nb.at.get((comp, x0 + dx, y0 + dy))) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
    for dx, dy, other in cells:
        if other is None or (present is not None and not present[dy + 1, dx + 1]):
            continue
        ox, oy = margin + dx * size, margin + dy * size                 # cell origin in window pixels
        x_a, y_a, x_b, y_b = max(ox, 0), max(oy, 0), min(ox + size, side), min(oy + size, side)
        if x_a >= x_b or y_a >= y_b:
            continue
        src = nb._image(other)
        img[y_a:y_b, x_a:x_b] = src[y_a - oy:y_b - oy, x_a - ox:x_b - ox]
        valid[y_a:y_b, x_a:x_b] = 1
        lines.extend(np.asarray(ln, dtype=np.float64) + (ox, oy) for ln in nb.rows[other].get("lines") or [])
    return img, lines, valid


def normalise_image(img: np.ndarray) -> np.ndarray:
    return ((img.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)


def make_target(lines, side: int, mpp: float, targets: Sequence[dict]) -> np.ndarray:
    return band_targets(lines, side, side, half_widths_px(targets, mpp))


def cut_gaps(rng: np.random.Generator, prob: np.ndarray, n_max: int = 3, r_px: Tuple[int, int] = (5, 16)) -> np.ndarray:
    """Synthetic occlusions: zero the probability in a few discs centred on confident road pixels."""
    out = prob.copy()
    ys, xs = np.nonzero(prob[-1] > 0.5)
    if len(ys) == 0:
        return out
    h, w = prob.shape[-2:]
    yy, xx = np.mgrid[0:h, 0:w]
    for _ in range(int(rng.integers(1, n_max + 1))):
        k = int(rng.integers(len(ys)))
        r = float(rng.uniform(*r_px))
        disc = (yy - ys[k]) ** 2 + (xx - xs[k]) ** 2 <= r * r
        out[:, disc] *= float(rng.uniform(0.0, 0.15))
    return out


def d4(arr: np.ndarray, k: int, flip: bool) -> np.ndarray:
    out = np.rot90(arr, k, axes=(-2, -1))
    if flip:
        out = out[..., ::-1]
    return np.ascontiguousarray(out)


class RefineData(torch.utils.data.Dataset):
    def __init__(self, ids: Sequence[str], probs: Dict[str, np.ndarray], mpp: Dict[str, float], nb: Neighbourhood, margin: int,
                 targets: Sequence[dict], train: bool, present: Optional[Dict[str, np.ndarray]] = None, gap_prob: float = 0.5, seed: int = 0):
        self.ids, self.probs, self.mpp, self.nb, self.margin = list(ids), probs, mpp, nb, int(margin)
        self.present = present or {}
        self.targets, self.train, self.gap_prob, self.seed = list(targets), bool(train), float(gap_prob), int(seed)
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        t = self.ids[i]
        p = self.probs[t].astype(np.float32) / 255.0
        side = p.shape[-1]
        img, lines, valid = window_image(self.nb, t, self.margin, self.present.get(t))
        y = make_target(lines, side, self.mpp[t], self.targets)
        x_img = normalise_image(img) * valid[None]
        weight = valid.astype(np.float32)
        m = self.margin
        weight[m:m + 256, m:m + 256] *= 2.0                   # the tile counts more than its margin
        if self.train:
            rng = np.random.default_rng((self.seed, self.epoch, i))
            if rng.random() < self.gap_prob:
                p = cut_gaps(rng, p)
            k, flip = int(rng.integers(4)), bool(rng.random() < 0.5)
            p, x_img, y, weight = d4(p, k, flip), d4(x_img, k, flip), d4(y, k, flip), d4(weight, k, flip)
        return torch.from_numpy(p), torch.from_numpy(x_img), torch.from_numpy(y), torch.from_numpy(weight)


def refine_loss(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    w = weight[:, None].expand_as(logits)
    bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * w).sum() / w.sum().clamp_min(1.0)
    p = torch.sigmoid(logits) * w
    inter = (p * target).sum((0, 2, 3))
    dice = 1.0 - (2 * inter + 1.0) / (p.sum((0, 2, 3)) + (target * w).sum((0, 2, 3)) + 1.0)
    return bce + dice.mean()
