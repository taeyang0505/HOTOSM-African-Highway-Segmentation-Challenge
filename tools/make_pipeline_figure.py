"""Figure: overview of the current pipeline (training, inference, vectorisation) with real tiles and predictions.

    python tools/make_pipeline_figure.py --out docs/figures/pipeline_overview
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.infer import load_probs  # noqa: E402
from hotroad.io import imread_rgb, parse_lines, read_rows  # noqa: E402
from hotroad.postprocess import PostCfg, prob_to_lines  # noqa: E402
from hotroad.skeleton import thin  # noqa: E402
from hotroad.testlike import read_layout  # noqa: E402

INK, MUTE = "#1f2933", "#6b7785"
C_DATA, C_MODEL, C_INFER, C_POST, C_EVAL, C_NEW = "#e8f1fb", "#fdf1dc", "#e6f4ea", "#f3e9f7", "#eef0f3", "#ffffff"
E_DATA, E_MODEL, E_INFER, E_POST, E_EVAL = "#4a86c5", "#d39a2c", "#3f9b5c", "#9457b3", "#8a94a3"
ROAD, PRED = "#ffd400", "#00e5ff"


def pick_tile(D: Path, layout, fold_of):
    """A fold-0 validation tile with all 8 neighbours in the fold, a junction in the label and a good prediction."""
    tiles = json.load(open(D / "eda/oof/tiles_ctx_lb2.json"))["profiles"]["lb"]
    at = {v: k for k, v in layout.items()}
    best = None
    for t, r in tiles.items():
        if fold_of.get(t) != 0 or t not in layout or not r.get("apls") or r["n_r"] < 420 or r["t_ref"] < 6:
            continue
        c, x, y = layout[t]
        nb = [at.get((c, x + dx, y + dy)) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
        if any(n is None or fold_of.get(n) != 0 for n in nb):
            continue
        f1 = 2 * r["hit_p"] / max(r["n_p"] + r["n_r"], 1)
        score = f1 + r["apls"]
        if best is None or score > best[0]:
            best = (score, t, nb)
    return best[1], best[2]


def draw_lines(img, lines, colour, thick=2, scale=1.0, off=(0, 0)):
    out = img.copy()
    for ln in lines:
        pts = np.round((np.asarray(ln) + np.asarray(off)) * scale).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], False, colour, thick, cv2.LINE_AA)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / "대회_data/HOTOSM"))
    ap.add_argument("--out", default="docs/figures/pipeline_overview")
    ap.add_argument("--tile")
    args = ap.parse_args()
    D = Path(args.data)
    rows = {r["ID"]: r for r in read_rows(D / "zindi/Train.csv", ("ID",))}
    layout = read_layout(D / "eda/layout.csv")
    fold_of = {r["ID"]: int(r["fold"]) for r in read_rows(D / "zindi/folds_spatial.csv", ("ID",))}
    tile, nb = pick_tile(D, layout, fold_of)
    if args.tile:
        tile = args.tile
        at = {v: k for k, v in layout.items()}
        c, x, y = layout[tile]
        nb = [at.get((c, x + dx, y + dy)) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
    print("tile", tile)
    img = imread_rgb(D / f"zindi/images/{tile}.png")
    label = parse_lines(rows[tile].get("geometry"))
    mpp = float(rows[tile]["metres_per_pixel"])
    mosaic = np.zeros((768, 768, 3), np.uint8)
    mos_lines = []
    for k, n in enumerate(nb):
        if n is None:
            continue
        oy, ox = (k // 3) * 256, (k % 3) * 256
        mosaic[oy:oy + 256, ox:ox + 256] = imread_rgb(D / f"zindi/images/{n}.png")
        mos_lines += [np.asarray(ln) + (ox, oy) for ln in parse_lines(rows[n].get("geometry"))]
    yel, cya = (255, 212, 0), (0, 229, 255)
    t_label = draw_lines(cv2.resize(img, (512, 512), interpolation=cv2.INTER_CUBIC), label, yel, 4, 2.0)
    # one augmented training window (rotation + zoom, cut from the mosaic)
    mat = cv2.getRotationMatrix2D((384, 384), 24, 1.12)
    mat[:, 2] += (128 - 384, 128 - 384)
    crop = cv2.warpAffine(mosaic, mat, (256, 256), flags=cv2.INTER_LINEAR)
    crop_lines = [np.asarray(ln) @ mat[:, :2].T + mat[:, 2] for ln in mos_lines]
    crop = np.clip(crop.astype(np.float32) * 1.08 + 6, 0, 255).astype(np.uint8)
    t_crop = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_CUBIC)
    def band(width_m):
        m = np.zeros((512, 512), np.uint8)
        for ln in crop_lines:
            cv2.polylines(m, [np.round(np.asarray(ln) * 2).astype(np.int32).reshape(-1, 1, 2)], False, 255, max(1, int(round(width_m / mpp * 2 * 1.12))), cv2.LINE_AA)
        return m
    t_wide, t_narrow = band(6.0), band(2.0)
    # prediction (out-of-fold, context inference) and its vectorisation
    cache = load_probs(D / "runs/oof_r1_ctxp/f0.npz")
    k = list(cache["ids"]).index(tile)
    prob = cache["probs"][k].astype(np.float32) / (255.0 if cache["probs"].dtype == np.uint8 else 1.0)
    margin = int(cache["margin"])
    post = PostCfg.from_dict(yaml.safe_load(open(Path(__file__).resolve().parents[1] / "configs/post_ctx_v4.yaml")))
    blend = post.channel_weights[0] * prob[0] + post.channel_weights[1] * prob[1]
    mask = blend > post.thr
    skel = thin(mask)
    pred = prob_to_lines(prob, mpp, post, presence=float(cache["presence"][k]), margin=margin)
    ctx = mosaic[256 - margin:512 + margin, 256 - margin:512 + margin]
    S = 512 / ctx.shape[0]
    def framed(a):
        a = cv2.resize(a, (512, 512), interpolation=cv2.INTER_CUBIC)
        cv2.rectangle(a, (int(margin * S), int(margin * S)), (int((margin + 256) * S), int((margin + 256) * S)), (255, 255, 255), 2)
        return a
    t_prob = framed(cv2.applyColorMap((np.clip(blend, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)[..., ::-1].copy())
    sk = np.zeros(mask.shape + (3,), np.uint8); sk[mask] = (70, 70, 90); sk[cv2.dilate(skel.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0] = (255, 255, 255)
    t_skel = framed(sk)
    t_final = draw_lines(cv2.resize(img, (512, 512), interpolation=cv2.INTER_CUBIC), pred, cya, 4, 2.0)
    t_mosaic = cv2.resize(mosaic, (512, 512), interpolation=cv2.INTER_AREA)
    for g in (1, 2):
        cv2.line(t_mosaic, (g * 512 // 3, 0), (g * 512 // 3, 511), (255, 255, 255), 1); cv2.line(t_mosaic, (0, g * 512 // 3), (511, g * 512 // 3), (255, 255, 255), 1)
    cv2.rectangle(t_mosaic, (512 // 3, 512 // 3), (511, 511), (0, 229, 255), 4)
    cv2.rectangle(t_mosaic, (512 // 3 + 4, 512 // 3 + 4), (2 * 512 // 3 - 4, 2 * 512 // 3 - 4), (255, 212, 0), 3)

    # ------------------------------------------------------------------ drawing
    W, H = 160.0, 92.0
    fig = plt.figure(figsize=(16, 9.2), dpi=220)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    plt.rcParams["font.family"] = "DejaVu Sans"

    def panel(y0, y1, face, title, sub):
        ax.add_patch(FancyBboxPatch((1.2, y0), W - 2.4, y1 - y0, boxstyle="round,pad=0,rounding_size=1.2", fc=face, ec="none", zorder=0))
        ax.text(2.6, y1 - 2.0, title, fontsize=12.5, fontweight="bold", color=INK, va="center")
        ax.text(2.6 + 1.25 * len(title) * 0.92 + 1.5, y1 - 2.05, sub, fontsize=8.6, color=MUTE, va="center")

    def box(x, y, w, h, text, fc="white", ec=INK, fs=8.2, bold=False, ls="-", tc=INK, lw=1.1):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.7", fc=fc, ec=ec, lw=lw, ls=ls, zorder=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold" if bold else "normal", zorder=3, linespacing=1.25)

    def arrow(x0, y0, x1, y1, colour=INK, ls="-", rad=0.0):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, lw=1.3, color=colour, ls=ls,
                                     connectionstyle=f"arc3,rad={rad}", zorder=4, shrinkA=0, shrinkB=0))

    def thumb(a, x, y, s, caption="", edge=INK, fs=7.6):
        iax = fig.add_axes([x / W, y / H, s / W, s / H]); iax.imshow(a, cmap="gray" if a.ndim == 2 else None, vmin=0, vmax=255)
        iax.set_xticks([]); iax.set_yticks([])
        for sp in iax.spines.values():
            sp.set_edgecolor(edge); sp.set_linewidth(1.2)
        if caption:
            ax.text(x + s / 2, y - 0.9, caption, ha="center", va="top", fontsize=fs, color=INK, linespacing=1.25)

    # ---- (a) training
    panel(62.5, 91, C_DATA, "(a) Training", "5 spatial folds  ·  one model per fold  ·  validation on the held-out fold")
    T, ty = 15.0, 69.0
    thumb(t_label, 4, ty, T, "7,246 tiles, 256 px, ~0.3 m/px\nOSM centrelines (WKT)", E_DATA)
    arrow(19.6, ty + T / 2, 24.4, ty + T / 2)
    thumb(t_crop, 25, ty, T, "mosaic window: tile + neighbours\nrotate · zoom · flip · colour", E_DATA)
    arrow(40.6, ty + T / 2, 45.0, ty + T / 2 + 3.9, rad=-0.15); arrow(40.6, ty + T / 2, 45.0, ty + T / 2 - 3.9, rad=0.15)
    thumb(t_wide, 45.6, ty + 7.9, 7.1, "", E_DATA); thumb(t_narrow, 45.6, ty, 7.1, "targets: 6 m band\nand 2 m band", E_DATA)
    ax.text(53.4, ty + 11.4, "6 m", fontsize=7.4, color=MUTE, va="center"); ax.text(53.4, ty + 3.5, "2 m", fontsize=7.4, color=MUTE, va="center")
    # network
    nx, ny, nh = 60.5, 68.2, 16.6
    ax.add_patch(FancyBboxPatch((nx, ny), 62.0, nh, boxstyle="round,pad=0,rounding_size=1.0", fc=C_MODEL, ec=E_MODEL, lw=1.4, zorder=1))
    ax.text(nx + 1.2, ny + nh - 1.5, "RoadNet", fontsize=9.4, fontweight="bold", color=INK, va="center")
    ax.add_patch(Polygon([[nx + 2, ny + 1.6], [nx + 2, ny + 12.6], [nx + 19, ny + 10.2], [nx + 19, ny + 4.0]], closed=True, fc="white", ec=INK, lw=1.1, zorder=2))
    ax.text(nx + 10.3, ny + 7.1, "Encoder\nConvNeXt-tiny\n(ImageNet-22k)", ha="center", va="center", fontsize=8.0, color=INK, zorder=3, linespacing=1.25)
    box(nx + 21.3, ny + 4.0, 7.6, 6.2, "D-Block\ndilated\nconvs", fs=7.4)
    ax.add_patch(Polygon([[nx + 31.2, ny + 4.0], [nx + 31.2, ny + 10.2], [nx + 47.2, ny + 12.6], [nx + 47.2, ny + 1.6]], closed=True, fc="white", ec=INK, lw=1.1, zorder=2))
    ax.text(nx + 39.6, ny + 7.1, "U-Net decoder\n+ full-resolution\nfusion", ha="center", va="center", fontsize=8.0, color=INK, zorder=3, linespacing=1.25)
    for xa, xb in ((nx + 19, nx + 21.3), (nx + 28.9, nx + 31.2)):
        arrow(xa, ny + 7.1, xb, ny + 7.1)
    ax.add_patch(FancyArrowPatch((nx + 8, ny + 12.0), (nx + 41, ny + 12.3), arrowstyle="-|>", mutation_scale=9, lw=1.0, color=MUTE, ls=(0, (3, 2)), connectionstyle="arc3,rad=-0.22", zorder=4))
    ax.text(nx + 60.6, ny + 15.2, "skip connections at 1/4 … 1/32", fontsize=6.9, color=MUTE, ha="right", va="center")
    box(nx + 49.6, ny + 10.3, 11.2, 3.6, "6 m band", fs=7.6); box(nx + 49.6, ny + 5.9, 11.2, 3.6, "2 m band", fs=7.6, bold=True); box(nx + 49.6, ny + 1.5, 11.2, 3.6, "tile has road?", fs=7.6)
    for yy in (12.1, 7.7, 3.3):
        arrow(nx + 47.2, ny + 7.1, nx + 49.6, ny + yy)
    arrow(53.2, ty + T / 2, nx, ty + T / 2)
    box(125.5, 77.4, 31.5, 7.2, "loss = BCE + Dice (both bands)\n+ 0.2 · BCE (tile has road?)", fc="white", ec=E_MODEL, fs=8.0)
    box(125.5, 68.3, 31.5, 7.4, "AdamW · cosine schedule · EMA\n30 epochs · batch 16 · 256 px\n× 5 folds  →  5 checkpoints", fc="white", ec=E_MODEL, fs=8.0)
    arrow(nx + 62.0, ny + 12.8, 125.5, 81.0)
    box(60.5, 63.2, 62.0, 4.1, "encoders and labels under evaluation (not in a submission yet)\nConvNeXt-small with 1.5× input (r2)  ·  SAM 2 Hiera  ·  SAM ViT-B  ·  DINOv2  ·  seam-continuous aligned labels",
        fc=C_NEW, ec=MUTE, fs=6.7, ls=(0, (4, 2)), tc=MUTE, lw=0.9)

    # ---- (b) inference
    panel(32.5, 60.5, C_INFER, "(b) Inference", "test tiles only  ·  neighbouring tiles give the context a single 75 m tile lacks")
    iy = 38.6
    box(4, iy + 2.2, 15, 10.6, "4,548 test tiles\n(unordered,\nno coordinates)", fc="white", ec=E_INFER, fs=8.0)
    arrow(19.3, iy + 7.5, 24.7, iy + 7.5)
    box(25, iy + 2.2, 17.5, 10.6, "layout recovery\nmatch tile borders\n→ grid position\nof every tile", fc="white", ec=E_INFER, fs=8.0)
    arrow(42.8, iy + 7.5, 47.2, iy + 7.5)
    thumb(t_mosaic, 47.6, iy, T, "stitched neighbourhood\nsliding 2×2-tile window (512 px)", E_INFER)
    arrow(63.0, iy + 7.5, 68.0, iy + 7.5)
    for j in range(5):
        box(68.6 + j * 0.9, iy + 1.3 + j * 0.9, 22.0, 8.6, "", fc="white", ec=E_MODEL, lw=1.0)
    box(68.6 + 3.6, iy + 1.3 + 3.6, 22.0, 8.6, "5 fold models\nRoadNet (ConvNeXt-tiny)\n× flip TTA", fc=C_MODEL, ec=E_MODEL, fs=8.0)
    arrow(94.6, iy + 7.5, 99.4, iy + 7.5)
    box(99.8, iy + 2.2, 17.5, 10.6, "average\nover windows\n(pyramid weights),\nviews and models", fc="white", ec=E_INFER, fs=8.0)
    arrow(117.6, iy + 7.5, 122.0, iy + 7.5)
    thumb(t_prob, 122.4, iy, T, "road probability\ntile + 64 px of its neighbours", E_INFER)
    ax.text(139.2, iy + 12.6, "white frame = the tile", fontsize=7.0, color=MUTE, va="center")
    ax.text(139.2, iy + 9.8, "the margin lets the\nvectoriser see roads\ncontinue past the border", fontsize=7.0, color=MUTE, va="top", linespacing=1.25)

    # ---- (c) vectorisation
    panel(1.2, 30.5, C_POST, "(c) Vectorisation and scoring", "probability map → road graph → WKT lines")
    vy = 8.0
    thumb(t_prob, 4, vy, T, "probability from (b)\nbands blended 0.065 : 0.935\nthreshold 0.40", E_INFER)
    arrow(19.6, vy + 7.5, 24.2, vy + 7.5)
    thumb(t_skel, 24.6, vy, T, "mask → 1-px skeleton\n→ nodes and edges", E_POST)
    arrow(40.0, vy + 7.5, 44.4, vy + 7.5)
    box(44.8, vy - 0.6, 34.5, 16.2, "graph cleaning\n" "· prune spurs, drop short pieces\n" "· bridge gaps along the heading\n" "· straighten Y-junctions\n" "· extend ends to the tile border\n" "· smooth, simplify, clip to the tile", fc="white", ec=E_POST, fs=7.9)
    arrow(79.6, vy + 7.5, 84.0, vy + 7.5)
    thumb(t_final, 84.4, vy, T, "centrelines of the tile\n(WKT MULTILINESTRING)", E_POST)
    arrow(99.8, vy + 7.5, 104.2, vy + 7.5)
    box(104.6, vy + 8.4, 23.0, 6.2, "submission.csv\n4,548 rows", fc="white", ec=E_POST, fs=8.0)
    box(104.6, vy + 0.2, 23.0, 6.6, "score = 0.5 · line F1\n+ 0.3 · APLS + 0.2 · TOPO", fc="white", ec=E_EVAL, fs=7.9)
    box(131.0, vy - 0.6, 26.0, 16.2, "validation\n5-fold out-of-fold predictions\nscored with a re-implementation\nof the organiser's scorer\n\nlocal 0.5935  |  leaderboard 0.5924", fc=C_EVAL, ec=E_EVAL, fs=7.7)
    arrow(127.9, vy + 3.5, 131.0, vy + 3.5, colour=E_EVAL)
    # between panels
    ax.plot([141.2, 141.2, 83.2], [68.3, 61.5, 61.5], color=E_MODEL, lw=1.3, zorder=4, solid_capstyle="round", solid_joinstyle="round")
    arrow(83.2, 61.5, 83.2, 53.4, colour=E_MODEL)
    ax.text(112.0, 60.55, "5 checkpoints", fontsize=7.2, color=MUTE, va="center", ha="center",
            bbox=dict(fc="white", ec="none", pad=1.2))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out) + ".png", dpi=220, facecolor="white")
    fig.savefig(str(out) + ".pdf", facecolor="white")
    print("wrote", str(out) + ".png")


if __name__ == "__main__":
    main()
