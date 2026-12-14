"""Training loss: BCE + Dice on the band targets, optional soft-clDice, tile-presence BCE."""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _soft_erode(x):
    a = -F.max_pool2d(-x, (3, 1), 1, (1, 0))
    b = -F.max_pool2d(-x, (1, 3), 1, (0, 1))
    return torch.min(a, b)


def _soft_open(x):
    return F.max_pool2d(_soft_erode(x), 3, 1, 1)


def soft_skeleton(x: torch.Tensor, iters: int) -> torch.Tensor:
    """Differentiable skeleton (Shit et al., clDice, CVPR 2021)."""
    skel = F.relu(x - _soft_open(x))
    for _ in range(iters):
        x = _soft_erode(x)
        delta = F.relu(x - _soft_open(x))
        skel = skel + F.relu(delta - skel * delta)
    return skel


def soft_cldice(prob: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, iters: int = 6,
                eps: float = 1.0) -> torch.Tensor:
    sp, st = soft_skeleton(prob, iters), soft_skeleton(target, iters)
    dims = (1, 2, 3)
    tprec = ((sp * target * valid).sum(dims) + eps) / ((sp * valid).sum(dims) + eps)
    tsens = ((st * prob * valid).sum(dims) + eps) / ((st * valid).sum(dims) + eps)
    return (1.0 - 2.0 * tprec * tsens / (tprec + tsens)).mean()


class RoadLoss(nn.Module):
    """total = w_bce * BCE + w_dice * Dice + w_cldice * clDice(channel `cldice_channel`) + w_presence * BCE(presence).

    Dice is computed over the whole batch per channel: most tiles hold few road
    pixels and some none, and per-sample Dice is very noisy in that regime.
    """

    def __init__(self, w_bce: float = 1.0, w_dice: float = 1.0, w_cldice: float = 0.0,
                 w_presence: float = 0.2, pos_weight: float = 1.0, cldice_iters: int = 6,
                 channel_weights: Optional[Sequence[float]] = None, normalise_channels: bool = True,
                 cldice_channel: int = 0, w_skel_recall: float = 0.0, skel_channel: int = 1, skel_iters: int = 8,
                 w_orient: float = 0.0, tol_channel: int = 1):
        super().__init__()
        self.normalise_channels = bool(normalise_channels)     # False: channel_weights are used as given (extra channels add loss)
        self.w_bce, self.w_dice, self.w_cldice, self.w_presence = w_bce, w_dice, w_cldice, w_presence
        self.cldice_iters = cldice_iters
        self.cldice_channel = int(cldice_channel)             # 0 = wide band (as before), 1 = narrow band
        # Skeleton Recall (Kirchhoff et al., ECCV 2024): recall of the predicted band on a thin tube around the label
        # centreline. Numerator and denominator only count tube pixels, so empty tiles add nothing.
        self.w_skel_recall, self.skel_channel, self.skel_iters = float(w_skel_recall), int(skel_channel), int(skel_iters)
        # orientation head (cross-entropy on road pixels) and the label-position tolerance zone (batch["tol"]): in
        # channel `tol_channel`, background pixels inside the zone are left out of BCE and Dice, so a road drawn up to
        # tol_m beside an offset label line costs nothing; the label band itself is still asked for (recall)
        self.w_orient, self.tol_channel = float(w_orient), int(tol_channel)
        self.register_buffer("pos_weight", torch.tensor(float(pos_weight)))
        self.channel_weights = None if channel_weights is None else torch.tensor(list(channel_weights), dtype=torch.float32)

    def forward(self, out: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        logits = out["logits"].float()
        target, valid = batch["y"], batch["valid"]
        cw = torch.ones(logits.shape[1], device=logits.device)
        if self.channel_weights is not None:
            cw = self.channel_weights.to(logits.device)
        if self.normalise_channels:
            cw = cw / cw.sum()

        bce_map = F.binary_cross_entropy_with_logits(logits, target, pos_weight=self.pos_weight, reduction="none")
        keep = valid.expand_as(logits)
        if "tol" in batch:
            k = self.tol_channel
            free = (batch["tol"] > 0.05) & (target[:, k:k + 1] < 0.02)
            keep = keep.clone()
            keep[:, k:k + 1] = keep[:, k:k + 1] * (~free).float()
        if "ign" in batch:
            # unlabelled-road zones: background there is not punished in any band channel (the label band still is asked for)
            free = (batch["ign"] > 0.05) & (target < 0.02)
            keep = keep.clone() * (~free).float()
        denom = keep.sum((0, 2, 3)).clamp(min=1.0)
        bce = ((bce_map * keep).sum((0, 2, 3)) / denom * cw).sum()

        prob = torch.sigmoid(logits) * keep
        tgt = target * keep
        inter = (prob * tgt).sum((0, 2, 3))
        dice = 1.0 - (2.0 * inter + 1.0) / (prob.sum((0, 2, 3)) + tgt.sum((0, 2, 3)) + 1.0)
        dice = (dice * cw).sum()

        total = self.w_bce * bce + self.w_dice * dice
        parts = {"bce": float(bce.detach()), "dice": float(dice.detach())}
        if self.w_cldice > 0:
            k = self.cldice_channel
            cl = soft_cldice(prob[:, k:k + 1], tgt[:, k:k + 1], valid, self.cldice_iters)
            total = total + self.w_cldice * cl
            parts["cldice"] = float(cl.detach())
        if self.w_skel_recall > 0:
            k = self.skel_channel
            with torch.no_grad():
                tube = F.max_pool2d(soft_skeleton((target[:, k:k + 1] > 0.5).float(), self.skel_iters), 3, 1, 1)
                tube = (tube > 0.5).float() * valid
            sr = 1.0 - ((prob[:, k:k + 1] * tube).sum() + 1.0) / (tube.sum() + 1.0)
            total = total + self.w_skel_recall * sr
            parts["skel_recall"] = float(sr.detach())
        if self.w_orient > 0 and "orient" in out and "orient" in batch:
            ori = F.cross_entropy(out["orient"].float(), batch["orient"], ignore_index=-1)
            if torch.isfinite(ori):
                total = total + self.w_orient * ori
                parts["orient"] = float(ori.detach())
        if self.w_presence > 0 and "presence" in out:
            pres = F.binary_cross_entropy_with_logits(out["presence"].float(), batch["has_road"])
            total = total + self.w_presence * pres
            parts["presence"] = float(pres.detach())
        return total, parts
