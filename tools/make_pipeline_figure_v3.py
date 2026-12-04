"""Figure 1: (a) one forward pass of the model, (b) the standard tile-by-tile use and where it breaks, (c) our pipeline.

    python tools/make_pipeline_figure_v3.py --out docs/figures/fig1_pipeline
Every picture in it is real: validation tiles, out-of-fold predictions, labels. Numbers come from docs/LB_CALIBRATION.md.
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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_pipeline_figure import draw_lines, pick_tile  # noqa: E402
from hotroad.infer import load_probs  # noqa: E402
from hotroad.io import imread_rgb, parse_lines, read_rows  # noqa: E402
from hotroad.postprocess import PostCfg, prob_to_lines  # noqa: E402
from hotroad.skeleton import thin  # noqa: E402
from hotroad.testlike import read_layout  # noqa: E402

INK, GREY, BAR = "#222222", "#8c8c8c", "#e6e6e6"
BLUE, RED, GREEN, ORANGE, PURPLE = "#2f6fbd", "#d0453a", "#2f9e57", "#e59a2f", "#7a52a8"
PAIRS = [("ID_006651", "ID_007886"), ("ID_002842", "ID_005711"), ("ID_011110", "ID_012177")]


def magma(p):
    return cv2.applyColorMap((np.clip(p, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)[..., ::-1].copy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / "대회_data/HOTOSM"))
    ap.add_argument("--out", default="docs/figures/fig1_pipeline")
    args = ap.parse_args()
    D = Path(args.data)
    rows = {r["ID"]: r for r in read_rows(D / "zindi/Train.csv", ("ID",))}
    layout = read_layout(D / "eda/layout.csv")
    at = {v: k for k, v in layout.items()}
    fold_of = {r["ID"]: int(r["fold"]) for r in read_rows(D / "zindi/folds_spatial.csv", ("ID",))}
    tile, nb = pick_tile(D, layout, fold_of)
    image = lambda t: imread_rgb(D / f"zindi/images/{t}.png")
    lines_of = lambda t: parse_lines(rows[t].get("geometry"))
    plain = load_probs(D / "runs/oof_r1/f0.npz"); ctx = load_probs(D / "runs/oof_r1_ctxp/f0.npz")
    ip = {t: i for i, t in enumerate(plain["ids"])}; ic = {t: i for i, t in enumerate(ctx["ids"])}
    m = int(ctx["margin"])
    def P(cache, i):
        p = cache["probs"][i].astype(np.float32)
        return p / 255.0 if cache["probs"].dtype == np.uint8 else p
    post = PostCfg.from_dict(yaml.safe_load(open(Path(__file__).resolve().parents[1] / "configs/post_ctx_v4.yaml")))
    w0, w1 = post.channel_weights

    # ---- pictures
    mosaic = np.zeros((768, 768, 3), np.uint8)
    for k, n in enumerate(nb):
        mosaic[(k // 3) * 256:(k // 3) * 256 + 256, (k % 3) * 256:(k % 3) * 256 + 256] = image(n)
    window = mosaic[256:768, 256:768].copy()                                   # tile i (top-left) with its right / lower neighbours
    cv2.line(window, (256, 0), (256, 511), (255, 255, 255), 1); cv2.line(window, (0, 256), (511, 256), (255, 255, 255), 1)
    prob = P(ctx, ic[tile]); mpp = float(rows[tile]["metres_per_pixel"])
    label = lines_of(tile)
    def bands(width_m):
        a = np.zeros((256, 256), np.uint8)
        for ln in label:
            cv2.polylines(a, [np.round(np.asarray(ln)).astype(np.int32).reshape(-1, 1, 2)], False, 255, max(1, int(round(width_m / mpp))), cv2.LINE_AA)
        return a
    blend = w0 * prob[0] + w1 * prob[1]
    mask = blend > post.thr
    pred = prob_to_lines(prob, mpp, post, presence=float(ctx["presence"][ic[tile]]), margin=m)
    S = 512 / (256 + 2 * m)
    def framed(a):
        a = cv2.resize(a, (512, 512), interpolation=cv2.INTER_CUBIC)
        cv2.rectangle(a, (int(m * S), int(m * S)), (int((m + 256) * S), int((m + 256) * S)), (255, 255, 255), 2)
        return a
    sk = np.zeros(mask.shape + (3,), np.uint8); sk[mask] = (70, 70, 90); sk[cv2.dilate(thin(mask).astype(np.uint8), np.ones((2, 2), np.uint8)) > 0] = (255, 255, 255)
    t_final = draw_lines(cv2.resize(image(tile), (512, 512), interpolation=cv2.INTER_CUBIC), pred, (0, 229, 255), 4, 2.0)
    t_mosaic = cv2.resize(mosaic, (540, 540), interpolation=cv2.INTER_AREA)
    for g in (1, 2):
        cv2.line(t_mosaic, (g * 180, 0), (g * 180, 539), (255, 255, 255), 1); cv2.line(t_mosaic, (0, g * 180), (539, g * 180), (255, 255, 255), 1)
    for (x, y), col in zip(((0, 0), (180, 0), (0, 180), (180, 180)), ((47, 111, 189), (229, 154, 47), (122, 82, 168), (0, 229, 255))):
        cv2.rectangle(t_mosaic, (x + 5, y + 5), (x + 355, y + 355), col, 4)
    cv2.rectangle(t_mosaic, (184, 184), (356, 356), (255, 214, 0), 3)

    def seam(a, b):                                                           # 128 px either side of the shared border
        return np.concatenate([a[:, 128:], b[:, :128]], axis=1)
    strips = []
    for l, r in PAIRS:
        img = seam(image(l), image(r))
        lab = np.zeros((256, 256, 3), np.uint8)
        for t, off in ((l, -128), (r, 128)):
            lab = draw_lines(lab, lines_of(t), (255, 255, 255), 2, 1.0, (off, 0))
        alone = magma(seam(w0 * P(plain, ip[l])[0] + w1 * P(plain, ip[l])[1], w0 * P(plain, ip[r])[0] + w1 * P(plain, ip[r])[1]))
        c = lambda t: (w0 * P(ctx, ic[t])[0] + w1 * P(ctx, ic[t])[1])[m:m + 256, m:m + 256]
        together = magma(seam(c(l), c(r)))
        for a in (img, lab, alone, together):
            for y in range(0, 256, 10):
                cv2.line(a, (128, y), (128, y + 4), (255, 255, 255), 1)
        strips.append((img, alone, together, lab))

    # ---- canvas
    W, H = 200.0, 139.0
    fig = plt.figure(figsize=(16, 11.12), dpi=220)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    plt.rcParams["font.family"] = ["Arial", "Helvetica", "DejaVu Sans"]
    plt.rcParams["mathtext.fontset"] = "cm"

    def T(x, y, s, fs=10, c=INK, ha="left", va="center", it=False, bold=False, **kw):
        ax.text(x, y, s, fontsize=fs, color=c, ha=ha, va=va, style="italic" if it else "normal", fontweight="bold" if bold else "normal", linespacing=1.3, **kw)

    def arrow(x0, y0, x1, y1, c=INK, lw=1.4, rad=0.0, ls="-", ms=12):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms, lw=lw, color=c, ls=ls,
                                     connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=5))

    def bar(x, y, w, h, s, fs=11, fc=BAR, c=INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0", fc=fc, ec="none", zorder=2))
        T(x + w / 2, y + h / 2, s, fs, c, ha="center", zorder=3)

    def trap(x, y, w, h, s, flip=False, ec=INK):
        d = h * 0.22
        pts = [[x, y], [x, y + h], [x + w, y + h - d], [x + w, y + d]] if not flip else [[x, y + d], [x, y + h - d], [x + w, y + h], [x + w, y]]
        ax.add_patch(Polygon(pts, closed=True, fc="white", ec=ec, lw=1.5, zorder=3))
        T(x + w / 2, y + h / 2, s, 9.5, ha="center", zorder=4)

    def thumb(a, x, y, w, h=None, ec=INK, lw=1.6, ls="-"):
        h = w if h is None else h
        iax = fig.add_axes([x / W, y / H, w / W, h / H]); iax.imshow(a, cmap="gray" if a.ndim == 2 else None, vmin=0, vmax=255, aspect="auto")
        iax.set_xticks([]); iax.set_yticks([])
        for sp in iax.spines.values():
            sp.set_edgecolor(ec); sp.set_linewidth(lw); sp.set_linestyle(ls)

    def dashed(x, y, w, h, c=BLUE):
        ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=c, lw=1.6, ls=(0, (3, 2)), zorder=6))

    # =========================================================== (a)
    thumb(window, 4, 108, 27, ec=GREEN, lw=2.2)
    T(4.8, 133.4, "tile $i$", 8.5, "white", bold=True, zorder=9, bbox=dict(fc="#00000088", ec="none", pad=1.5))
    T(3, 103.6, "input window $x_w$", 10.5); T(3, 100.4, "2×2 tiles on one canvas · 512×512×3", 9, GREY)
    arrow(32.6, 121.5, 37.4, 121.5)
    trap(37.8, 115.2, 9.4, 12.6, "ConvNeXt\ntiny enc.")
    dashed(36.6, 114.0, 11.8, 15.0)
    ax.plot([47.2, 50.5, 50.5, 55.0], [121.5, 121.5, 107.0, 107.0], color=INK, lw=1.4, zorder=5); arrow(55.0, 107.0, 56.2, 107.0)
    bar(57.5, 123.0, 91.0, 10.6, "U-Net decoder     ·     256 → 128 → 64 → 48 ch     ·     D-Block (dilations 1, 2, 4) at 1/32", 11.5)
    feats = [("96 ch · 128²", 5.4, PURPLE), ("192 ch · 64²", 4.3, PURPLE), ("384 ch · 32²", 3.3, PURPLE), ("768 ch · 16²", 2.5, PURPLE)]
    fx = 59.0
    for k, (name, s, col) in enumerate(feats):
        for j in range(3):
            ax.add_patch(Rectangle((fx + j * 0.9, 107.0 - s / 2 + j * 0.9 - 0.9), s, s, fc=col, ec="white", lw=0.8, alpha=0.55 + 0.15 * j, zorder=3 + j))
        cx = fx + s / 2 + 0.9
        arrow(cx, 111.6, cx, 122.8)
        T(cx, 101.6, name, 8.6, PURPLE, ha="center"); T(cx, 98.8, f"stride {4 * 2 ** k}", 8.0, GREY, ha="center")
        fx += 21.5
    T(141.0, 106.6, "skip connections:\nevery encoder stage\nfeeds the decoder", 8.6, GREY, it=True)
    ax.plot([148.5, 152.5], [128.3, 128.3], color=INK, lw=1.4, zorder=5); arrow(152.5, 128.3, 154.0, 128.3)
    trap(154.4, 122.2, 7.6, 12.2, "1×1\nheads", flip=True)
    arrow(162.2, 128.3, 166.6, 128.3)
    thumb(magma(prob[0]), 170.6, 113.4, 22, ec=ORANGE, lw=2.0); thumb(magma(prob[1]), 167.0, 110.0, 22, ec=ORANGE, lw=2.2)
    T(167.0, 106.6, r"$\hat y_w$: 6 m band and 2 m band", 10.5); T(167.0, 103.4, "512×512×2 sigmoid  +  p(tile has a road)", 9, GREY)
    # training signal
    thumb(bands(6.0), 118.0, 88.0, 8.2, ec=BLUE, lw=1.6); thumb(bands(2.0), 127.4, 88.0, 8.2, ec=BLUE, lw=1.6)
    dashed(116.8, 86.9, 20.0, 10.4)
    T(115.4, 94.0, "training target $y$: OSM centrelines\ndrawn as 6 m and 2 m bands", 9.5, ha="right")
    T(115.4, 88.6, "the label sits 1.0 m (median) beside the road", 9, RED, ha="right", it=True)
    T(139.2, 93.6, r"$\mathcal{L}=\sum_{b}\,[\,\mathrm{BCE}+\mathrm{Dice}\,](\hat y_b,\,y_b)\;+\;0.2\,\mathrm{BCE}(\hat p,\;[\,y\neq\varnothing\,])$", 11.5)
    T(139.2, 88.8, "AdamW · cosine · EMA 0.999 · 30 epochs · 5 spatial folds → 5 models $f_{\\theta_1..\\theta_5}$", 9, GREY)
    T(3, 94.0, "experiments change only what is boxed in blue:", 9.8, BLUE)
    T(3, 90.6, "encoder (ConvNeXt-S, SAM 2 Hiera, SAM ViT-B, DINOv2) and labels (seam-continuous alignment)", 9.2, BLUE)
    T(3, 87.2, "decoder, loss and schedule stay untouched", 9.2, BLUE)
    T(W / 2, 82.6, "(a) One forward pass of the base model: RoadNet (ConvNeXt-tiny U-Net, 30.8 M parameters)", 14.5, ha="center")
    ax.plot([2, W - 2], [79.6, 79.6], color=GREY, lw=1.4, ls=(0, (4, 3)))
    ax.plot([99.5, 99.5], [2.5, 77.6], color=GREY, lw=1.4, ls=(0, (4, 3)))

    # =========================================================== (b)
    T(49.5, 74.6, r"$\hat y_i \;=\; f_\theta(\,x_i\,)$", 15, ha="center")
    T(73.0, 74.9, "each tile alone:\n75 m of ground", 9.4, RED, it=True)
    by = 64.4
    for k, (lab, yy) in enumerate((("$x_i$", by + 4.3), ("$x_j$", by - 4.3))):
        ax.add_patch(Rectangle((6, yy - 3.2), 6.4, 6.4, fc="white", ec=GREEN, lw=2.2, zorder=3)); T(9.2, yy, lab, 10.5, ha="center")
        arrow(12.8, yy, 17.4, yy); bar(17.8, yy - 3.0, 12.0, 6.0, "RoadNet", 10); arrow(30.2, yy, 34.8, yy)
        ax.add_patch(Rectangle((35.2, yy - 3.2), 6.4, 6.4, fc="#fde9c9", ec=ORANGE, lw=2.2, zorder=3)); T(38.4, yy, ("$\\hat y_i$", "$\\hat y_j$")[k], 10.5, ha="center")
    
    ax.plot([42.2, 46.0], [by + 4.3, by + 0.6], color=RED, lw=1.6); ax.plot([42.2, 46.0], [by - 4.3, by - 0.6], color=RED, lw=1.6)
    T(47.2, by + 1.2, "roads disagree at the shared border", 10, RED)
    T(47.2, by - 2.2, "a road leaving tile $i$ enters tile $j$ somewhere else, or not at all", 8.8, RED, it=True)
    T(47.2, by - 6.0, "border mismatch, median of 594 borders: 9.6", 9, GREY)
    # strips: columns = three shared borders, rows = image / alone / label
    sx, sw, gap = 22.5, 14.4, 2.6
    row_y = {"image": 38.4, "alone": 23.2, "label": 8.0}
    for c, (img, alone, together, lab) in enumerate(strips):
        x = sx + c * (sw + gap)
        thumb(img, x, row_y["image"], sw, ec=INK, lw=1.2); thumb(alone, x, row_y["alone"], sw, ec=RED, lw=2.4); thumb(lab, x, row_y["label"], sw, ec=GREEN, lw=2.4)
        T(x + sw / 2, 54.2, f"border {c + 1}", 9.4, ha="center")
    T(20.6, row_y["image"] + sw / 2, "two tiles\nat their\nshared border", 9, GREY, ha="right")
    T(20.6, row_y["alone"] + sw / 2, "tile by tile", 10, RED, ha="right"); T(20.6, row_y["label"] + sw / 2, "label", 10, GREEN, ha="right")
    T(74.6, 45.6, "dashed line =\nthe tile border", 8.6, GREY)
    T(74.6, 30.4, "kinks and\ndead ends at\nthe border", 9, RED, it=True)
    T(74.6, 15.2, "OSM roads\nrun straight\nthrough", 9, GREEN, it=True)
    T(49.5, -1.2 + 2.6, "", 9)
    # =========================================================== (c)
    T(150.0, 74.6, r"$\hat y_i \;=\; \frac{1}{Z}\sum_{w \ni i}\;\sum_{k=1}^{5}\;\pi_w\; f_{\theta_k}(\,x_w\,)\,|_{\,i}$", 15, ha="center")
    cy = 52.0
    thumb(t_mosaic, 103.5, cy, 17.5, ec=GREEN, lw=2.2)
    T(112.2, cy - 2.2, "tile $i$ and its 8 neighbours", 9.2, ha="center"); T(112.2, cy - 5.0, "4 overlapping 2×2 windows", 8.6, GREY, ha="center")
    T(103.5, cy + 19.6, "layout recovered by matching tile borders", 8.8, GREY, it=True)
    arrow(121.6, cy + 8.75, 126.0, cy + 8.75, c=BLUE, lw=3.6, ms=16)
    bar(126.6, cy + 4.4, 17.0, 8.8, "RoadNet\n×5 folds × flip", 9.8)
    arrow(144.0, cy + 8.75, 148.2, cy + 8.75)
    thumb(framed(magma(blend)), 148.8, cy, 17.5, ec=ORANGE, lw=2.2)
    T(157.5, cy - 2.2, r"$\hat y_i$ with 64 px of margin", 9.2, ha="center"); T(157.5, cy - 5.0, "white frame = tile $i$", 8.6, GREY, ha="center")
    T(168.6, cy + 14.2, "context: +0.028", 11.5, BLUE, bold=True); T(168.6, cy + 10.8, "leaderboard 0.5643 → 0.5924", 9.4, BLUE, it=True)
    T(168.6, cy + 6.4, "border mismatch 9.6 → 4.5", 9.4, BLUE, it=True)
    T(168.6, cy + 1.6, "weights are the same\nas in (b)", 8.8, GREY)
    # vectoriser
    vy = 22.6
    ax.plot([157.5, 157.5, 112.2], [cy - 6.8, 43.2, 43.2], color=INK, lw=1.4, zorder=5); arrow(112.2, 43.2, 112.2, vy + 17.9)
    thumb(framed(sk), 103.5, vy, 17.5, ec=PURPLE, lw=2.2)
    T(112.2, vy - 2.2, "mask → 1-px skeleton → graph", 9.2, ha="center")
    arrow(121.6, vy + 8.75, 125.0, vy + 8.75)
    ops = [(r"$0.065\,\hat y^{6m}+0.935\,\hat y^{2m} > 0.40$", INK), ("spurs under 6.9 m pruned", INK), ("pieces under 47 m dropped unless they reach the border", INK),
           ("gaps up to 9.8 m bridged within 26° of the heading", INK), ("Y-junctions straightened (moved up to 5.5 m)", INK), ("ends within 15 px extended to the tile border", INK)]
    ax.add_patch(FancyBboxPatch((125.6, vy - 1.2), 49.6, 20.0, boxstyle="round,pad=0,rounding_size=1.0", fc="#f3eef8", ec=PURPLE, lw=1.6, zorder=2))
    T(127.2, vy + 16.6, "graph vectoriser", 10.2, PURPLE, bold=True)
    for k, (s, col) in enumerate(ops):
        T(127.2, vy + 13.6 - k * 2.75, "· " + s if not s.startswith("$") else s, 8.4, col)
    arrow(175.5, vy + 8.75, 178.6, vy + 8.75)
    thumb(t_final, 179.2, vy, 17.5, ec=BLUE, lw=2.2)
    T(188.0, vy - 2.2, "WKT lines of tile $i$", 9.2, ha="center")
    T(173.8, vy + 16.6, "re-tuned: +0.004 · junctions: +0.002", 8.6, BLUE, it=True, ha="right")
    # what is still lost
    ly = 13.0
    T(103.5, ly + 4.6, "what is still lost (5-fold validation, share of road length)", 9.6, bold=True)
    segs = [(82.4, GREEN, "found 82.4%"), (6.9, ORANGE, "6.9"), (9.4, RED, "9.4"), (1.4, PURPLE, "")]
    x0, scale = 124.0, 0.72
    T(123.0, ly + 0.4, "labelled roads", 9, ha="right")
    for v, col, s in segs:
        ax.add_patch(Rectangle((x0, ly - 1.0), v * scale, 2.8, fc=col, ec="white", lw=0.8, alpha=0.85, zorder=3))
        if s:
            T(x0 + v * scale / 2, ly + 0.4, s, 7.8, "white", ha="center", bold=True, zorder=4)
        x0 += v * scale
    T(123.0, ly - 3.4, "predicted roads", 9, ha="right")
    x0 = 124.0
    for v, col, s in ((88.0, GREEN, "also in the label 88%"), (12.0, "#b23a8a", "12")):
        ax.add_patch(Rectangle((x0, ly - 4.8), v * scale, 2.8, fc=col, ec="white", lw=0.8, alpha=0.85, zorder=3))
        T(x0 + v * scale / 2, ly - 3.4, s, 7.8, "white", ha="center", bold=True, zorder=4); x0 += v * scale
    lx = 124.0
    for col, name in ((ORANGE, "weak signal"), (RED, "not visible in the image"), (PURPLE, "lost in vectorising (1.4)"), ("#b23a8a", "road not in the label")):
        ax.add_patch(Rectangle((lx, ly - 7.9), 1.5, 1.5, fc=col, ec="none", alpha=0.85)); T(lx + 2.1, ly - 7.15, name, 8.2, GREY); lx += 3.6 + 0.70 * len(name)
    T(150.0, 1.9, "(c) Ours: neighbours as context, then graph vectorisation", 14.5, ha="center", bold=True)
    T(49.5, 2.4 - 3.2 + 3.2, "", 9)
    T(49.5, 5.3, "leaderboard 0.5643   (line F1 0.573 · APLS 0.564 · TOPO 0.543)", 9.4, GREY, ha="center")
    T(49.5, 1.9, "(b) Standard: one tile at a time", 14.5, ha="center")
    # leaderboard line of (b), placed above its caption inside the strip block is too tight: put it right of the strips
    T(76.6, 4.6 + 3.0, "", 9)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out) + ".png", dpi=220, facecolor="white"); fig.savefig(str(out) + ".pdf", facecolor="white")
    print("wrote", str(out) + ".png")


if __name__ == "__main__":
    main()
