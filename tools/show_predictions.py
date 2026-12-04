"""Current predictions, one tile per error type: image | road probability | lines coloured by match.

    python tools/show_predictions.py --out docs/figures/predictions_examples.png
Out-of-fold context predictions of the submitted model family (r1, 5 folds) with the current post-processing.
A point counts as matched when the other line passes within 4 px (the leaderboard's line-F1 tolerance).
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
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.infer import load_probs  # noqa: E402
from hotroad.io import imread_rgb, parse_lines, read_rows  # noqa: E402
from hotroad.metrics import ScoreCfg, score_tile  # noqa: E402
from hotroad.postprocess import PostCfg, prob_to_lines  # noqa: E402
from hotroad.scorer_raster import draw_mask  # noqa: E402

TOL = 4.0
COL = {"label_ok": (255, 214, 0), "label_miss": (255, 0, 200), "pred_ok": (0, 229, 255), "pred_false": (255, 40, 40)}
CASES = [("good", "matches the label"), ("shifted", "road found, label drawn beside it"), ("missed", "labelled road not predicted"),
         ("false", "predicted road not in the label"), ("typical", "a tile at the average score")]


def classify(r):
    if not r.get("n_p") or not r.get("n_r") or r.get("apls") is None:
        return None
    p, q, a = r["hit_p"] / r["n_p"], r["hit_r"] / r["n_r"], r["apls"]
    ratio = r["n_p"] / r["n_r"]
    if r["n_r"] < 380:
        return None
    if p > 0.93 and q > 0.93 and a > 0.93:
        return "good"
    if p < 0.35 and q < 0.35 and 0.8 < ratio < 1.25 and a > 0.5:
        return "shifted"
    if q < 0.5 and p > 0.8:
        return "missed"
    if p < 0.62 and q > 0.75 and ratio > 1.3:
        return "false"
    if 0.55 < p < 0.68 and 0.50 < q < 0.64 and 0.5 < a < 0.7:
        return "typical"
    return None


def coloured(img, lines, other_mask, ok, bad, scale, thick):
    dist = ndimage.distance_transform_edt(~other_mask) if other_mask.any() else np.full(other_mask.shape, 1e9)
    for ln in lines:
        ln = np.asarray(ln, dtype=np.float64)
        seg = np.hypot(*np.diff(ln, axis=0).T)
        t = np.concatenate([[0], np.cumsum(seg)])
        if t[-1] <= 0:
            continue
        s = np.arange(0, t[-1] + 1e-6, 1.0)
        pts = np.stack([np.interp(s, t, ln[:, 0]), np.interp(s, t, ln[:, 1])], axis=1)
        ij = np.clip(pts.astype(int), 0, 255)
        good = dist[ij[:, 1], ij[:, 0]] <= TOL
        for a, b, g in zip(pts[:-1], pts[1:], good[:-1]):
            cv2.line(img, tuple(np.round(a * scale).astype(int)), tuple(np.round(b * scale).astype(int)), ok if g else bad, thick, cv2.LINE_AA)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / "대회_data/HOTOSM"))
    ap.add_argument("--post", default=str(Path(__file__).resolve().parents[1] / "configs/post_ctx_v4.yaml"))
    ap.add_argument("--out", default="docs/figures/predictions_examples.png")
    ap.add_argument("--pick", type=int, default=0, help="take the n-th candidate of every type (0 = the one with most road)")
    args = ap.parse_args()
    D = Path(args.data)
    saved = json.load(open(D / "eda/oof/tiles_ctx_lb2.json"))
    tiles, inside = saved["profiles"]["lb"], saved["interior"]
    groups = {}
    for t, r in tiles.items():
        c = classify(r) if inside.get(t) else None
        if c:
            groups.setdefault(c, []).append((r["n_r"], t))
    share = {c: len(v) for c, v in groups.items()}
    rows = {r["ID"]: r for r in read_rows(D / "zindi/Train.csv", ("ID",))}
    where = {}
    for k in range(5):
        cache = load_probs(D / f"runs/oof_r1_ctxp/f{k}.npz")
        for i, t in enumerate(cache["ids"]):
            where[t] = (cache, i)
    post = PostCfg.from_dict(yaml.safe_load(open(args.post)))
    cfg = ScoreCfg(profile="lb")
    S = 3
    fig, axes = plt.subplots(3, len(CASES), figsize=(3.3 * len(CASES), 10.4), dpi=170)
    for j, (case, text) in enumerate(CASES):
        cand = sorted(groups.get(case, []), reverse=True)
        tile = cand[min(args.pick, len(cand) - 1)][1]
        cache, i = where[tile]
        prob = cache["probs"][i].astype(np.float32) / (255.0 if cache["probs"].dtype == np.uint8 else 1.0)
        m = int(cache["margin"]); mpp = float(rows[tile]["metres_per_pixel"])
        label = parse_lines(rows[tile].get("geometry"))
        pred = prob_to_lines(prob, mpp, post, presence=float(cache["presence"][i]), margin=m)
        r = score_tile(pred, label, mpp, (256, 256), cfg)
        img = imread_rgb(D / f"zindi/images/{tile}.png")
        blend = (post.channel_weights[0] * prob[0] + post.channel_weights[1] * prob[1])[m:m + 256, m:m + 256]
        over = cv2.resize(img, (256 * S, 256 * S), interpolation=cv2.INTER_CUBIC)
        over = (over.astype(np.float32) * 0.62).astype(np.uint8)
        lm, pm = draw_mask(label, 256, 256), draw_mask(pred, 256, 256)
        coloured(over, label, pm, COL["label_ok"], COL["label_miss"], S, 3)
        coloured(over, pred, lm, COL["pred_ok"], COL["pred_false"], S, 3)
        p = r["hit_p"] / max(r["n_p"], 1); q = r["hit_r"] / max(r["n_r"], 1)
        apls = "–" if r["apls"] is None else f"{r['apls']:.2f}"
        topo = 2 * r["t_hit"] / max(r["t_pred"] + r["t_ref"], 1)
        axes[0, j].imshow(img); axes[1, j].imshow(blend, cmap="magma", vmin=0, vmax=1); axes[2, j].imshow(over)
        axes[0, j].set_title(f"{case}: {text}\n{tile} · {mpp:.3f} m/px", fontsize=9.5)
        axes[2, j].set_xlabel(f"line precision {p:.2f} · recall {q:.2f}\nAPLS {apls} · TOPO {topo:.2f}", fontsize=9.5)
        print(case, tile, f"P {p:.2f} R {q:.2f} APLS {apls} TOPO {topo:.2f}", "| tiles of this type:", share.get(case, 0))
    for a in axes.ravel():
        a.set_xticks([]); a.set_yticks([])
    for a, name in zip(axes[:, 0], ("image", "road probability", "label vs prediction")):
        a.set_ylabel(name, fontsize=10.5)
    handles = [plt.Line2D([0], [0], color=np.array(COL[k]) / 255, lw=3.5) for k in ("label_ok", "label_miss", "pred_ok", "pred_false")]
    fig.legend(handles, ["label, matched (≤ 4 px)", "label, missed", "prediction, matched", "prediction, not in the label"], loc="lower center", ncol=4, fontsize=10, frameon=False)
    fig.suptitle("Out-of-fold predictions of the submitted pipeline (r1 ×5, context inference), one tile per error type", fontsize=12.5, y=0.985)
    fig.tight_layout(rect=(0, 0.035, 1, 0.975))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, facecolor="white")
    print("wrote", args.out, "| interior tiles:", sum(1 for t in tiles if inside.get(t)))


if __name__ == "__main__":
    main()
