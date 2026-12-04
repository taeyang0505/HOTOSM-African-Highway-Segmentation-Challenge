"""Figure: the target pipeline with every candidate under evaluation in place, each marked with its evidence so far.

    python tools/make_pipeline_figure_v2.py --out docs/figures/pipeline_target
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_pipeline_figure import (C_DATA, C_EVAL, C_INFER, C_MODEL, C_POST, E_DATA, E_EVAL, E_INFER, E_MODEL, E_POST, INK, MUTE,  # noqa: E402
                                  draw_lines, pick_tile)
from hotroad.infer import load_probs  # noqa: E402
from hotroad.io import imread_rgb, parse_lines, read_rows  # noqa: E402
from hotroad.postprocess import PostCfg, prob_to_lines  # noqa: E402
from hotroad.skeleton import thin  # noqa: E402
from hotroad.testlike import read_layout  # noqa: E402

OK, MEAS, RUN, PLAN = "#2e9e5b", "#d08a18", "#3d7cc9", "#8a94a3"      # on the leaderboard / measured on validation / training now / planned


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / "대회_data/HOTOSM"))
    ap.add_argument("--out", default="docs/figures/pipeline_target")
    args = ap.parse_args()
    D = Path(args.data)
    rows = {r["ID"]: r for r in read_rows(D / "zindi/Train.csv", ("ID",))}
    refined = {r["ID"]: parse_lines(r.get("geometry")) for r in read_rows(D / "zindi/Train_aligned_field.csv", ("ID",))}
    layout = read_layout(D / "eda/layout.csv")
    fold_of = {r["ID"]: int(r["fold"]) for r in read_rows(D / "zindi/folds_spatial.csv", ("ID",))}
    tile, nb = pick_tile(D, layout, fold_of)
    img = imread_rgb(D / f"zindi/images/{tile}.png")
    label = parse_lines(rows[tile].get("geometry"))
    mpp = float(rows[tile]["metres_per_pixel"])
    mosaic = np.zeros((768, 768, 3), np.uint8)
    mos_lines = []
    for k, n in enumerate(nb):
        oy, ox = (k // 3) * 256, (k % 3) * 256
        mosaic[oy:oy + 256, ox:ox + 256] = imread_rgb(D / f"zindi/images/{n}.png")
        mos_lines += [np.asarray(ln) + (ox, oy) for ln in refined.get(n, [])]
    big = cv2.resize(img, (512, 512), interpolation=cv2.INTER_CUBIC)
    t_label = draw_lines(draw_lines(big, label, (255, 212, 0), 3, 2.0), refined.get(tile, []), (60, 255, 120), 3, 2.0)
    mat = cv2.getRotationMatrix2D((384, 384), 24, 1.12)
    mat[:, 2] += (128 - 384, 128 - 384)
    crop = np.clip(cv2.warpAffine(mosaic, mat, (256, 256), flags=cv2.INTER_LINEAR).astype(np.float32) * 1.08 + 6, 0, 255).astype(np.uint8)
    crop_lines = [np.asarray(ln) @ mat[:, :2].T + mat[:, 2] for ln in mos_lines]
    t_crop = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_CUBIC)
    def band(width_m):
        m = np.zeros((512, 512), np.uint8)
        for ln in crop_lines:
            cv2.polylines(m, [np.round(np.asarray(ln) * 2).astype(np.int32).reshape(-1, 1, 2)], False, 255, max(1, int(round(width_m / mpp * 2 * 1.12))), cv2.LINE_AA)
        return m
    t_wide, t_narrow = band(6.0), band(2.0)
    cache = load_probs(D / "runs/oof_r1_ctxp/f0.npz")
    k = list(cache["ids"]).index(tile)
    prob = cache["probs"][k].astype(np.float32) / (255.0 if cache["probs"].dtype == np.uint8 else 1.0)
    margin = int(cache["margin"])
    post = PostCfg.from_dict(yaml.safe_load(open(Path(__file__).resolve().parents[1] / "configs/post_ctx_v4.yaml")))
    blend = post.channel_weights[0] * prob[0] + post.channel_weights[1] * prob[1]
    mask = blend > post.thr
    pred = prob_to_lines(prob, mpp, post, presence=float(cache["presence"][k]), margin=margin)
    S = 512 / (256 + 2 * margin)
    def framed(a):
        a = cv2.resize(a, (512, 512), interpolation=cv2.INTER_CUBIC)
        cv2.rectangle(a, (int(margin * S), int(margin * S)), (int((margin + 256) * S), int((margin + 256) * S)), (255, 255, 255), 2)
        return a
    t_prob = framed(cv2.applyColorMap((np.clip(blend, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)[..., ::-1].copy())
    sk = np.zeros(mask.shape + (3,), np.uint8); sk[mask] = (70, 70, 90); sk[cv2.dilate(thin(mask).astype(np.uint8), np.ones((2, 2), np.uint8)) > 0] = (255, 255, 255)
    t_skel = framed(sk)
    t_final = draw_lines(big, pred, (0, 229, 255), 4, 2.0)
    t_mosaic = cv2.resize(mosaic, (512, 512), interpolation=cv2.INTER_AREA)
    for g in (1, 2):
        cv2.line(t_mosaic, (g * 512 // 3, 0), (g * 512 // 3, 511), (255, 255, 255), 1); cv2.line(t_mosaic, (0, g * 512 // 3), (511, g * 512 // 3), (255, 255, 255), 1)
    cv2.rectangle(t_mosaic, (512 // 3, 512 // 3), (511, 511), (0, 229, 255), 4)
    cv2.rectangle(t_mosaic, (512 // 3 + 4, 512 // 3 + 4), (2 * 512 // 3 - 4, 2 * 512 // 3 - 4), (255, 212, 0), 3)

    W, H = 160.0, 98.0
    fig = plt.figure(figsize=(16, 9.8), dpi=220)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    plt.rcParams["font.family"] = "DejaVu Sans"

    def panel(y0, y1, face, title, sub):
        ax.add_patch(FancyBboxPatch((1.2, y0), W - 2.4, y1 - y0, boxstyle="round,pad=0,rounding_size=1.2", fc=face, ec="none", zorder=0))
        ax.text(2.6, y1 - 2.0, title, fontsize=12.5, fontweight="bold", color=INK, va="center")
        ax.text(2.6 + 1.25 * len(title) * 0.92 + 1.5, y1 - 2.05, sub, fontsize=8.6, color=MUTE, va="center")

    def box(x, y, w, h, text, fc="white", ec=INK, fs=8.0, bold=False, ls="-", tc=INK, lw=1.1, ha="center"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.7", fc=fc, ec=ec, lw=lw, ls=ls, zorder=2))
        ax.text(x + (w / 2 if ha == "center" else 1.2), y + h / 2, text, ha=ha, va="center", fontsize=fs, color=tc, fontweight="bold" if bold else "normal", zorder=3, linespacing=1.25)

    def badge(x, y, text, colour):
        ax.text(x, y, text, ha="right", va="center", fontsize=6.6, color="white", fontweight="bold", zorder=6,
                bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.6", fc=colour, ec="none"))

    def arrow(x0, y0, x1, y1, colour=INK, ls="-", rad=0.0, lw=1.3):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, lw=lw, color=colour, ls=ls,
                                     connectionstyle=f"arc3,rad={rad}", zorder=4, shrinkA=0, shrinkB=0))

    def thumb(a, x, y, s, caption="", edge=INK, fs=7.5):
        iax = fig.add_axes([x / W, y / H, s / W, s / H]); iax.imshow(a, cmap="gray" if a.ndim == 2 else None, vmin=0, vmax=255)
        iax.set_xticks([]); iax.set_yticks([])
        for sp in iax.spines.values():
            sp.set_edgecolor(edge); sp.set_linewidth(1.2)
        if caption:
            ax.text(x + s / 2, y - 0.9, caption, ha="center", va="top", fontsize=fs, color=INK, linespacing=1.25)

    # legend
    for text, colour, right in (("planned", PLAN, 157.4), ("training now (fold 0)", RUN, 150.6), ("measured on validation", MEAS, 135.6), ("on the leaderboard", OK, 120.0)):
        badge(right, H - 2.05, text, colour)
    ax.text(106.6, H - 2.05, "evidence so far:", fontsize=7.6, color=MUTE, ha="right", va="center")

    # ---- (a) training
    panel(62.0, 97.2, C_DATA, "(a) Training", "5 spatial folds per model family")
    T, ty = 15.0, 73.5
    thumb(t_label, 4, ty, T, "label refinement: OSM line (yellow)\nmoved onto the road by a shift field\ncontinuous across tiles (green)", E_DATA)
    badge(19.0, ty + T + 1.3, "fold 0: +0.006 (rigid version)", MEAS)
    arrow(19.6, ty + T / 2, 24.4, ty + T / 2)
    thumb(t_crop, 25, ty, T, "mosaic window: tile + neighbours\nrotate · zoom · flip · colour", E_DATA)
    arrow(40.6, ty + T / 2, 45.0, ty + T / 2 + 3.9, rad=-0.15); arrow(40.6, ty + T / 2, 45.0, ty + T / 2 - 3.9, rad=0.15)
    thumb(t_wide, 45.6, ty + 7.9, 7.1, "", E_DATA); thumb(t_narrow, 45.6, ty, 7.1, "targets: 6 m band\nand 2 m band", E_DATA)
    arrow(53.2, ty + T / 2, 58.4, ty + T / 2)
    # encoder bank
    bx, by, bw, bh = 58.8, 66.6, 47.0, 26.4
    ax.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0,rounding_size=1.0", fc=C_MODEL, ec=E_MODEL, lw=1.4, zorder=1))
    ax.text(bx + 1.2, by + bh - 1.6, "Encoder bank  (pretrained, fine-tuned end to end)", fontsize=8.8, fontweight="bold", color=INK, va="center")
    encs = [("ConvNeXt-tiny", "ImageNet-22k · 256 px input", "in sub06", OK),
            ("ConvNeXt-small", "ImageNet-22k · 1.5× input", "5 folds: +0.005", MEAS),
            ("SAM 2 Hiera-B+", "SA-1B / SA-V masks · 2× input", "training", RUN),
            ("SAM ViT-B", "SA-1B masks · 2× input · ViT pyramid", "queued", RUN),
            ("DINOv2 ViT-B", "LVD-142M self-supervised · 2× input · ViT pyramid", "queued", RUN)]
    for j, (name, desc, tag, colour) in enumerate(encs):
        yy = by + bh - 7.2 - j * 4.5
        ax.add_patch(FancyBboxPatch((bx + 1.2, yy), bw - 2.4, 3.8, boxstyle="round,pad=0,rounding_size=0.6", fc="white", ec=INK, lw=1.0, zorder=2))
        ax.text(bx + 2.2, yy + 1.9, name, fontsize=7.9, fontweight="bold", color=INK, va="center", zorder=3)
        ax.text(bx + 14.6, yy + 1.9, desc, fontsize=6.9, color=MUTE, va="center", zorder=3)
        badge(bx + bw - 1.8, yy + 1.9, tag, colour)
    arrow(bx + bw, by + bh / 2, bx + bw + 3.4, by + bh / 2)
    dx = bx + bw + 3.8
    box(dx, by + 13.6, 22.0, 12.8, "shared head\nD-Block (dilated convs)\n+ U-Net decoder\n+ full-resolution fusion", fc=C_MODEL, ec=E_MODEL, fs=7.9)
    box(dx, by + 7.4, 10.4, 4.4, "6 m band", fs=7.5); box(dx + 11.6, by + 7.4, 10.4, 4.4, "2 m band", fs=7.5, bold=True)
    arrow(dx + 5.2, by + 13.6, dx + 5.2, by + 11.8); arrow(dx + 16.8, by + 13.6, dx + 16.8, by + 11.8)
    box(dx, by, 22.0, 5.6, "BCE + Dice per band\nAdamW · cosine · EMA", fc="white", ec=E_MODEL, fs=7.5)
    box(dx + 25.4, by + 13.6, 21.0, 12.8, "5 folds × 5 families\n→ 25 checkpoints\n\nvalidated out of fold,\nweights for the\nensemble fitted there", fc="white", ec=E_MODEL, fs=7.6)
    arrow(dx + 22.0, by + 20.0, dx + 25.4, by + 20.0)
    box(dx + 25.4, by, 21.0, 11.8, "self-training round\ntest tiles + ensemble\npseudo-labels join the\ntraining set (automatic)", fc="white", ec=PLAN, fs=7.4, ls=(0, (4, 2)))
    badge(dx + 46.0, by + 11.6, "planned", PLAN)

    # ---- (b) inference
    panel(32.0, 60.2, C_INFER, "(b) Inference", "test tiles only  ·  neighbouring tiles give the context a single 75 m tile lacks")
    badge(131.0, 58.2, "context inference: +0.028 on the leaderboard", OK)
    iy = 38.2
    box(4, iy + 2.2, 15, 10.6, "4,548 test tiles\n(unordered,\nno coordinates)", fc="white", ec=E_INFER)
    arrow(19.3, iy + 7.5, 24.7, iy + 7.5)
    box(25, iy + 2.2, 17.5, 10.6, "layout recovery\nmatch tile borders\n→ grid position\nof every tile", fc="white", ec=E_INFER)
    arrow(42.8, iy + 7.5, 47.2, iy + 7.5)
    thumb(t_mosaic, 47.6, iy, T, "stitched neighbourhood\nsliding 2×2-tile window (512 px)", E_INFER)
    arrow(63.0, iy + 7.5, 67.6, iy + 7.5)
    for j in range(5):
        box(68.2 + j * 0.9, iy + 0.6 + j * 0.9, 24.0, 9.6, "", fc="white", ec=E_MODEL, lw=1.0)
    box(68.2 + 3.6, iy + 0.6 + 3.6, 24.0, 9.6, "25 models\n5 encoder families × 5 folds\n× flip TTA", fc=C_MODEL, ec=E_MODEL)
    arrow(96.2, iy + 7.5, 100.4, iy + 7.5)
    box(100.8, iy + 2.2, 18.0, 10.6, "weighted average\nover windows, views,\nfolds and families", fc="white", ec=E_INFER)
    arrow(119.1, iy + 7.5, 123.0, iy + 7.5)
    thumb(t_prob, 123.4, iy, T, "road probability\ntile + 64 px of its neighbours", E_INFER)
    # ---- (c) vectorisation
    panel(1.2, 30.2, C_POST, "(c) Vectorisation and scoring", "probability map → road graph → WKT lines")
    vy = 8.2
    thumb(t_prob, 4, vy, T, "probability from (b)\nbands blended 0.065 : 0.935\nthreshold 0.40", E_INFER)
    arrow(19.6, vy + 7.5, 23.6, vy + 7.5)
    thumb(t_skel, 24.0, vy, T, "mask → 1-px skeleton\n→ nodes and edges", E_POST)
    arrow(39.4, vy + 7.5, 43.0, vy + 7.5)
    box(43.4, vy - 0.6, 27.0, 16.2, "graph cleaning (rules)\n· prune spurs, drop short pieces\n· straighten Y-junctions\n· extend ends to the border\n· smooth, simplify, clip", fc="white", ec=E_POST, fs=7.6)
    badge(70.0, vy + 15.6, "re-tuned: +0.004 (5 folds)", MEAS)
    arrow(70.7, vy + 7.5, 74.2, vy + 7.5)
    box(74.6, vy - 0.6, 23.4, 16.2, "connection model\nfor every candidate link\n(gap, dead end, junction):\nkeep / bridge / drop,\nlearned from out-of-fold\ngraphs vs. labels", fc="white", ec=PLAN, fs=7.5, ls=(0, (4, 2)))
    badge(97.6, vy + 15.6, "planned (replaces gap rules)", PLAN)
    arrow(98.3, vy + 7.5, 101.8, vy + 7.5)
    thumb(t_final, 102.2, vy, T, "centrelines of the tile\n(WKT MULTILINESTRING)", E_POST)
    arrow(117.6, vy + 7.5, 121.2, vy + 7.5)
    box(121.6, vy + 8.6, 35.4, 7.0, "submission.csv  ·  score = 0.5 · line F1\n+ 0.3 · APLS + 0.2 · TOPO", fc="white", ec=E_POST, fs=7.6)
    box(121.6, vy - 0.6, 35.4, 7.8, "validation: local re-implementation of the scorer,\n5-fold out of fold  (0.5935 local | 0.5924 leaderboard)\nevery setting above the best real score is logged", fc=C_EVAL, ec=E_EVAL, fs=7.0)
    # links between panels
    cx = dx + 23.7
    ax.plot([dx + 25.4, cx, cx, 83.8], [by + 15.4, by + 15.4, 61.1, 61.1], color=E_MODEL, lw=1.3, zorder=4, solid_joinstyle="round")
    ax.text(104.0, 60.2, "25 checkpoints", fontsize=7.0, color=MUTE, va="center", ha="center", bbox=dict(fc="white", ec="none", pad=1.0))
    arrow(83.8, 61.1, 83.8, iy + 14.0, colour=E_MODEL)
    ax.plot([146.5, 146.5], [iy + 15.0, by], color=PLAN, lw=1.2, ls=(0, (4, 2)), zorder=4)
    ax.plot([138.6, 146.5], [iy + 15.0, iy + 15.0], color=PLAN, lw=1.2, ls=(0, (4, 2)), zorder=4)
    arrow(146.5, by - 0.6, 146.5, by, colour=PLAN)
    ax.text(147.4, 60.9, "pseudo-labels", fontsize=6.9, color=MUTE, va="center")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out) + ".png", dpi=220, facecolor="white")
    fig.savefig(str(out) + ".pdf", facecolor="white")
    print("wrote", str(out) + ".png")


if __name__ == "__main__":
    main()
