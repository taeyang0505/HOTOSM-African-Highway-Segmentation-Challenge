"""Where does the OSM label line sit relative to the road in the image? Real tiles, zoomed.

    python tools/show_label_offsets.py --out docs/figures/label_offsets.png
Top row: tiles whose label is furthest from our predicted centreline (rigid shift fitted per tile, eda/align_report.json);
bottom row: tiles at the median shift. Yellow = OSM label, cyan = our prediction (out-of-fold, context inference).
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.infer import load_probs  # noqa: E402
from hotroad.io import imread_rgb, parse_lines, read_rows  # noqa: E402
from hotroad.postprocess import PostCfg, prob_to_lines  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / "대회_data/HOTOSM"))
    ap.add_argument("--out", default="docs/figures/label_offsets.png")
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    D = Path(args.data)
    rows = {r["ID"]: r for r in read_rows(D / "zindi/Train.csv", ("ID",))}
    shift = {t: np.array(v) for t, v in json.load(open(D / "eda/align_report.json")).items()}
    saved = json.load(open(D / "eda/oof/tiles_ctx_lb2.json"))
    tiles, inside = saved["profiles"]["lb"], saved["interior"]
    ok = [t for t in shift if inside.get(t) and tiles.get(t, {}).get("n_r", 0) >= 350 and tiles[t].get("n_p", 0) >= 300]
    mag = np.array([np.hypot(*shift[t]) for t in ok])
    order = np.argsort(mag)
    rng = np.random.default_rng(args.seed)
    def around(q, n):
        c = int(q * (len(ok) - 1))
        pool = order[max(0, c - 40):c + 40]
        return [ok[i] for i in rng.choice(pool, n, replace=False)]
    groups = [("label far from the road (95th percentile of the fitted shift)", around(0.95, args.cols)),
              ("typical tile (median shift)", around(0.50, args.cols))]
    where = {}
    for k in range(5):
        cache = load_probs(D / f"runs/oof_r1_ctxp/f{k}.npz")
        for i, t in enumerate(cache["ids"]):
            where[t] = (cache, i)
    post = PostCfg.from_dict(yaml.safe_load(open(Path(__file__).resolve().parents[1] / "configs/post_ctx_v4.yaml")))
    S = 4
    fig, axes = plt.subplots(2, args.cols, figsize=(4.6 * args.cols, 9.9), dpi=150)
    for r, (title, ids) in enumerate(groups):
        for c, t in enumerate(ids):
            cache, i = where[t]
            prob = cache["probs"][i].astype(np.float32) / 255.0
            mpp = float(rows[t]["metres_per_pixel"])
            pred = prob_to_lines(prob, mpp, post, presence=float(cache["presence"][i]), margin=int(cache["margin"]))
            img = cv2.resize(imread_rgb(D / f"zindi/images/{t}.png"), (256 * S, 256 * S), interpolation=cv2.INTER_CUBIC)
            for lines, col in ((pred, (0, 229, 255)), (parse_lines(rows[t].get("geometry")), (255, 214, 0))):
                for ln in lines:
                    cv2.polylines(img, [np.round(np.asarray(ln) * S * 4).astype(np.int32).reshape(-1, 1, 2)], False, col, 2, cv2.LINE_AA, 2)
            o = shift[t]
            ax = axes[r, c]
            ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{t}   label is {np.hypot(*o):.1f} m off  (dx {o[0]:+.1f}, dy {o[1]:+.1f} m)", fontsize=9.5)
            ax.plot([40, 40 + 2.0 / mpp * S], [256 * S - 40, 256 * S - 40], color="white", lw=3)
            ax.text(40, 256 * S - 55, "2 m", color="white", fontsize=9, va="bottom")
        axes[r, 0].set_ylabel(title, fontsize=10.5)
    handles = [plt.Line2D([0], [0], color=np.array(c) / 255, lw=3) for c in ((255, 214, 0), (0, 229, 255))]
    fig.legend(handles, ["OSM label (the answer we are scored against)", "our predicted centreline"], loc="lower center", ncol=2, fontsize=11, frameon=False)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, facecolor="white")
    print("wrote", args.out, "| tiles with a fitted shift:", len(ok), "| shift magnitude median", round(float(np.median(mag)), 2), "m, 90%", round(float(np.percentile(mag, 90)), 2), "m, 95%", round(float(np.percentile(mag, 95)), 2), "m")


if __name__ == "__main__":
    main()
