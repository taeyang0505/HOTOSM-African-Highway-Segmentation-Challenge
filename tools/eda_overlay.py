"""Contact sheet: reference centrelines (yellow) and predictions (cyan) over the imagery.

    python -I tools/eda_overlay.py --probs F0/val_tta.npz ... --post POST.yaml --data-dir DATA/zindi \
        --tiles-json per_tile.json --pick low --n 12 --out sheet.jpg
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.infer import load_probs  # noqa: E402
from hotroad.io import imread_rgb, parse_lines, read_rows  # noqa: E402
from hotroad.postprocess import PostCfg, prob_to_lines  # noqa: E402


def draw(img, lines, colour, scale, thickness=1):
    for ln in lines:
        pts = np.round(np.asarray(ln, dtype=np.float64) * scale * 8).astype(np.int32)
        cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, colour, thickness, cv2.LINE_AA, shift=3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--tiles-json", required=True, help="per-tile results written by lb_estimate.py --save-tiles")
    ap.add_argument("--profile", default="vector")
    ap.add_argument("--pick", default="random", choices=["random", "low", "miss", "fp", "mid", "high"])
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--scale", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--plain", action="store_true", help="also show the untouched image next to each overlay")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    d = Path(args.data_dir)
    labels = {r["ID"]: parse_lines(r.get("geometry")) for r in read_rows(d / "Train.csv", ("ID",))}
    info = json.loads(Path(args.tiles_json).read_text())
    tiles, mpp = info["profiles"][args.profile], info["mpp"]
    keep = [t for t in info["weights"]]

    def f1(t):
        r = tiles[t]
        p = r["hit_p"] / r["n_p"] if r["n_p"] else 0.0
        q = r["hit_r"] / r["n_r"] if r["n_r"] else 0.0
        return 2 * p * q / (p + q) if p + q else 0.0

    both = [t for t in keep if info["pred_len_px"][t] > 0 and info["ref_len_px"][t] > 0]
    rng = np.random.default_rng(args.seed)
    if args.ids:
        chosen = list(args.ids)
    elif args.pick == "miss":
        pool = [t for t in keep if info["pred_len_px"][t] == 0 and info["ref_len_px"][t] * mpp[t] > 20]
        chosen = list(rng.choice(pool, args.n, replace=False))
    elif args.pick == "fp":
        pool = [t for t in keep if info["pred_len_px"][t] > 0 and info["ref_len_px"][t] == 0]
        chosen = list(rng.choice(pool, min(args.n, len(pool)), replace=False))
    else:
        order = sorted(both, key=f1)
        n = len(order)
        pool = {"random": order, "low": order[: n // 5], "mid": order[2 * n // 5: 3 * n // 5], "high": order[4 * n // 5:]}[args.pick]
        chosen = list(rng.choice(pool, args.n, replace=False))

    cache = {}
    for path in args.probs:
        c = load_probs(path)
        index = {t: k for k, t in enumerate(c["ids"])}
        for t in chosen:
            if t in index:
                cache[t] = (c["probs"][index[t]], float(c["presence"][index[t]]))
    post = PostCfg.from_dict(yaml.safe_load(Path(args.post).read_text()))
    s = args.scale
    panels = []
    for t in chosen:
        img = imread_rgb(d / "images" / f"{t}.png")
        big = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        over = big.copy()
        prob, pres = cache[t]
        pred = prob_to_lines(prob, mpp[t], post, pres)
        draw(over, labels[t], (255, 235, 0), s)
        draw(over, pred, (0, 255, 255), s)
        r = tiles[t]
        text = f"{t[-8:]} F1 {f1(t):.2f} APLS {'-' if r['apls'] is None else format(r['apls'], '.2f')} pres {pres:.2f}"
        cv2.rectangle(over, (0, 0), (over.shape[1], 18), (0, 0, 0), -1)
        cv2.putText(over, text, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        # 10 m scale bar
        bar = int(round(10.0 / mpp[t] * s))
        cv2.line(over, (6, over.shape[0] - 8), (6 + bar, over.shape[0] - 8), (255, 255, 255), 2)
        panel = np.hstack([big, over]) if args.plain else over
        panels.append(cv2.copyMakeBorder(panel, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(40, 40, 40)))
    rows = []
    for k in range(0, len(panels), args.cols):
        row = panels[k:k + args.cols]
        while len(row) < args.cols:
            row.append(np.zeros_like(panels[0]))
        rows.append(np.hstack(row))
    sheet = np.vstack(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), sheet[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"{args.out}: {sheet.shape[1]}x{sheet.shape[0]}, tiles: {' '.join(chosen)}")


if __name__ == "__main__":
    main()
