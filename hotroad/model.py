"""Segmentation network: timm encoder + U-Net decoder + full-resolution refinement.

Only encoders whose pretrained weights are openly licensed for commercial use are
meant to be used here (the competition requires weights "openly available to everyone"
and openly licensed external data). Verified on the Hugging Face model cards:
    convnext_tiny.fb_in22k_ft_in1k      apache-2.0
    tf_efficientnetv2_s.in21k_ft_in1k   apache-2.0
    resnet34.a1_in1k / resnet50.a1_in1k apache-2.0
    sam2_hiera_*.fb_r896_2pt1 / fb_r1024_2pt1   apache-2.0 (SAM 2.1 image encoders; hierarchical, strides 4..32)
    samvit_base_patch16.sa1b            apache-2.0 (SAM image encoder; plain ViT, see ViTPyramid)
    vit_*_patch14_reg4_dinov2.lvd142m   apache-2.0 (DINOv2 with registers; plain ViT, see ViTPyramid)
Avoid: ConvNeXt-V2 (CC BY-NC), SegFormer/MiT (NVIDIA non-commercial), DINOv3 (own licence).
"""
from __future__ import annotations

from typing import Dict, Sequence

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Sequential):
    def __init__(self, cin: int, cout: int, k: int = 3):
        super().__init__(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class DecoderBlock(nn.Module):
    def __init__(self, cin: int, cskip: int, cout: int):
        super().__init__()
        self.conv = nn.Sequential(ConvBNAct(cin + cskip, cout), ConvBNAct(cout, cout))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class DBlock(nn.Module):
    """Cascade of dilated convolutions with summed outputs (D-LinkNet centre block).

    A 256-px tile is only ~70 m wide, so the deepest features have to see the whole
    tile to keep a road connected across occlusions."""

    def __init__(self, ch: int, rates: Sequence[int] = (1, 2, 4)):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(ch, ch, 3, padding=r, dilation=r) for r in rates])

    def forward(self, x):
        out, y = x, x
        for conv in self.convs:
            y = F.relu(conv(y))
            out = out + y
        return out


_VIT_DEPTH = (("giant", 40), ("huge", 32), ("large", 24))


class ViTPyramid(nn.Module):
    """Plain ViT (one feature map at stride = patch size) -> four maps at 1/4, 1/2, 1 and 2 times that stride.

    The simple feature pyramid of ViTDet: the U-Net decoder needs a shallow-to-deep list like a hierarchical
    encoder gives. Features are taken after four evenly spaced blocks."""

    def __init__(self, name: str, pretrained: bool, drop_path: float):
        super().__init__()
        depth = next((d for key, d in _VIT_DEPTH if key in name), 12)
        take = tuple(depth * k // 4 - 1 for k in (1, 2, 3, 4))
        kw = dict(features_only=True, pretrained=pretrained, out_indices=take, drop_path_rate=drop_path)
        try:
            self.vit = timm.create_model(name, dynamic_img_size=True, **kw)      # position embedding follows the input size
        except TypeError:
            self.vit = timm.create_model(name, **kw)                             # SAM ViT resamples it by itself
        ch = self.vit.feature_info.channels()[-1]
        self.patch = int(self.vit.feature_info.reduction()[-1])
        self.channels = [ch // 4, ch // 2, ch, ch]
        self.up4 = nn.Sequential(nn.ConvTranspose2d(ch, ch // 2, 2, stride=2), nn.BatchNorm2d(ch // 2), nn.GELU(),
                                 nn.ConvTranspose2d(ch // 2, ch // 4, 2, stride=2))
        self.up2 = nn.ConvTranspose2d(ch, ch // 2, 2, stride=2)
        self.down2 = nn.MaxPool2d(2)

    def forward(self, x):
        f = self.vit(x)
        return [self.up4(f[0]), self.up2(f[1]), f[2], self.down2(f[3])]


def _is_plain_vit(name: str) -> bool:
    return name.startswith(("vit_", "samvit_", "eva02_"))


class RoadNet(nn.Module):
    def __init__(self, encoder: str = "convnext_tiny.fb_in22k_ft_in1k", pretrained: bool = True,
                 out_channels: int = 2, dec_channels: Sequence[int] = (256, 128, 64, 48, 32),
                 in_scale: float = 1.0, center: str = "dblock", drop_path: float = 0.1,
                 presence: bool = True, stem_channels: int = 24, orient_bins: int = 0):
        super().__init__()
        self.in_scale = float(in_scale)
        self.patch = 0                                       # > 0: plain ViT with this patch size
        if _is_plain_vit(encoder):
            self.encoder = ViTPyramid(encoder, pretrained, drop_path)
            self.patch = self.encoder.patch
            chs = self.encoder.channels
        else:
            kw = dict(features_only=True, pretrained=pretrained)
            try:
                self.encoder = timm.create_model(encoder, drop_path_rate=drop_path, **kw)
            except TypeError:
                self.encoder = timm.create_model(encoder, **kw)
            chs = self.encoder.feature_info.channels()          # shallow -> deep
        n = len(chs)
        dec = list(dec_channels)[:n]                         # deep -> shallow
        if len(dec) < n:
            raise ValueError(f"dec_channels needs at least {n} entries for {encoder}")
        self.lateral = nn.ModuleList([ConvBNAct(chs[i], dec[n - 1 - i], 1) for i in range(n)])
        self.center = DBlock(dec[0]) if center == "dblock" else nn.Identity()
        self.blocks = nn.ModuleList([DecoderBlock(dec[k], dec[k + 1], dec[k + 1]) for k in range(n - 1)])
        last = dec[n - 1]
        self.stem = nn.Sequential(ConvBNAct(3, stem_channels), ConvBNAct(stem_channels, stem_channels))
        self.fuse = nn.Sequential(ConvBNAct(last + stem_channels, last), ConvBNAct(last, last))
        self.head = nn.Conv2d(last, out_channels, 1)
        # auxiliary orientation classifier (training signal only; inference reads "logits" alone)
        self.orient = nn.Conv2d(last, int(orient_bins), 1) if int(orient_bins) > 0 else None
        self.presence = None
        if presence:
            self.presence = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2),
                                          nn.Linear(dec[0], 128), nn.ReLU(inplace=True), nn.Linear(128, 1))

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        height, width = x.shape[-2:]
        xi = x
        if self.patch:
            # plain ViT: one token per 16 px of the scaled image, whatever the patch size (14 for DINOv2, 16 for SAM);
            # the whole image is resized uniformly, so nothing shifts
            gh, gw = max(2, 2 * round(height * self.in_scale / 32)), max(2, 2 * round(width * self.in_scale / 32))
            xi = F.interpolate(x, size=(gh * self.patch, gw * self.patch), mode="bilinear", align_corners=False)
            h, w, ph, pw = height, width, 0, 0
        else:
            if self.in_scale != 1.0:
                xi = F.interpolate(x, scale_factor=self.in_scale, mode="bilinear", align_corners=False)
            h, w = xi.shape[-2:]
            ph, pw = (-h) % 32, (-w) % 32
            if ph or pw:
                xi = F.pad(xi, (0, pw, 0, ph), mode="replicate")
        # .contiguous(): ConvNeXt hands back permuted views, and batch norm on those breaks
        # the backward pass on Apple's MPS backend ("view size is not compatible ...")
        feats = [lat(f.contiguous()) for lat, f in zip(self.lateral, self.encoder(xi))]      # shallow -> deep
        y = self.center(feats[-1])
        out: Dict[str, torch.Tensor] = {}
        if self.presence is not None:
            out["presence"] = self.presence(y).squeeze(1)
        for block, skip in zip(self.blocks, feats[-2::-1]):
            y = block(y, skip)
        # back to the native grid: undo the padding and the input scaling in one resize
        full = (height, width) if self.patch else (int(round((h + ph) / self.in_scale)), int(round((w + pw) / self.in_scale)))
        y = F.interpolate(y, size=full, mode="bilinear", align_corners=False)[..., :height, :width]
        y = self.fuse(torch.cat([y, self.stem(x)], dim=1))
        out["logits"] = self.head(y)
        if self.orient is not None and self.training:
            out["orient"] = self.orient(y)
        return out


def build_model(cfg: dict) -> RoadNet:
    return RoadNet(**cfg)
