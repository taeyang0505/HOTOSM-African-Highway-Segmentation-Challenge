"""Figure: the tiles that cost most TOPO holes (or most missed label pixels), label in white, prediction in yellow.

    python -I tools/eda_metric/show_heavy_tiles.py --probs CACHE.npz --post configs/post_ctx_v4.yaml --anatomy DATA/eda/metric/anatomy_X.json \
        --by topo_fn|f1_fn|apls0 --n 12 --out docs/figures/heavy_topo.jpg
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hotroad.io import imread_rgb  # noqa: E402
from hotroad.postprocess import PostCfg, probs_to_lines  # noqa: E402
from tile_anatomy import DATA, load_all  # noqa: E402

K = 3


def draw(img, lines, colour, width):
    for ln in lines:
        cv2.polylines(img, [np.round(np.asarray(ln, dtype=float) * K * 8).astype(np.int32).reshape(-1, 1, 2)], False, colour, width, cv2.LINE_AA, 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--anatomy", required=True)
    ap.add_argument("--by", default="topo_fn")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--tiles", nargs="*", default=[], help="explicit tile IDs instead of a ranking")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    an = json.load(open(args.anatomy))
    if args.by == "topo_fn":
        key = lambda t: an[t]["w"] * (an[t]["t_ref"] - an[t]["t_hit"])
    elif args.by == "f1_fn":
        key = lambda t: an[t]["w"] * (an[t]["n_r"] - an[t]["hit_r"])
    elif args.by == "f1_fp":
        key = lambda t: an[t]["w"] * (an[t]["n_p"] - an[t]["hit_p"])
    else:
        key = lambda t: (1.0 if an[t]["apls"] == 0 else 0.0) * an[t]["n_r"]
    picks = list(args.tiles) or sorted(an, key=key, reverse=True)[args.skip:args.skip + args.n]
    labels, probs, mpps, presence, present, margin, keep, weights = load_all(args.probs, args.post, 4)
    post = PostCfg.from_dict(yaml.safe_load(Path(args.post).read_text()))
    lines = probs_to_lines({t: probs[t] for t in picks}, mpps, post, workers=0, presence={t: presence[t] for t in picks}, margin=margin,
                           present={t: present[t] for t in picks} if present else None)
    cells = []
    for t in picks:
        img = cv2.resize(imread_rgb(DATA / "zindi" / "images" / f"{t}.png"), (256 * K, 256 * K), interpolation=cv2.INTER_CUBIC)
        plain = img.copy()
        over = (img * 0.8).astype(np.uint8)
        draw(over, labels[t], (255, 255, 255), 2)
        draw(over, lines[t], (255, 220, 0), 2)
        m = margin
        p = probs[t][:, m:m + 256, m:m + 256].astype(np.float32) / 255.0
        heat = cv2.resize(np.clip(post.channel_weights[0] * p[0] + post.channel_weights[1] * p[1], 0, 1), (256 * K, 256 * K), interpolation=cv2.INTER_LINEAR)
        heat = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[:, :, ::-1]
        a = an[t]
        txt = f"{t}  nodes {a['nodes']}  holes {int(a['t_ref'])} hit {int(a['t_hit'])}  F1 R {a['hit_r'] / max(a['n_r'], 1):.2f} P {a['hit_p'] / max(a['n_p'], 1):.2f}  APLS {a['apls'] if a['apls'] is None else round(a['apls'], 2)}"
        cv2.putText(plain, txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(plain, txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        gap = np.full((256 * K, 4, 3), 255, np.uint8)
        cells.append(np.concatenate([plain, gap, over, gap, heat], 1))
    rows = []
    for i in range(0, len(cells), 2):
        pair = cells[i:i + 2]
        if len(pair) < 2:
            pair.append(np.full_like(pair[0], 255))
        rows += [np.concatenate([pair[0], np.full((pair[0].shape[0], 12, 3), 255, np.uint8), pair[1]], 1), np.full((8, pair[0].shape[1] * 2 + 12, 3), 255, np.uint8)]
    out = np.concatenate(rows[:-1], 0)
    cv2.imwrite(args.out, cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 82])
    print(args.out, picks)


if __name__ == "__main__":
    main()
