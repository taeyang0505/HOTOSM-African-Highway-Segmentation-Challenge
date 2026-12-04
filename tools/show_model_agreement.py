"""Figure: three differently built models draw the same line; the label sits beside it.

    python -I tools/show_model_agreement.py --out docs/figures/model_agreement.png [--tiles ID ID ID]

Fold-0 context predictions of ConvNeXt-tiny, SAM 2 Hiera-B+ and DINOv2 ViT-B (each trained separately, different
pretraining), same post-processing, drawn over the tile together with the OSM label. Tiles are picked automatically:
long roads, the three models within 1.5 px of each other on average, the label 3..7 px away from them.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.infer import load_probs  # noqa: E402
from hotroad.io import imread_rgb, parse_lines, read_rows  # noqa: E402
from hotroad.postprocess import PostCfg, probs_to_lines  # noqa: E402
from hotroad.scorer_raster import draw_mask  # noqa: E402
from hotroad.testlike import interior_tiles, read_folds, read_layout  # noqa: E402

DATA = Path.home() / "대회_data" / "HOTOSM"
RUNS = (("ConvNeXt-tiny", "w1_base_f0", (255, 220, 0)), ("SAM 2 Hiera-B+", "w1_hiera_bp_t_f0", (0, 229, 255)),
        ("DINOv2 ViT-B", "w1_dinov2_b_t_f0", (255, 64, 220)))
LABEL = (255, 255, 255)
K = 4                                                        # drawing scale


def lines_of(path, post):
    c = load_probs(path)
    margin = int(c["margin"])
    probs = {t: c["probs"][i] for i, t in enumerate(c["ids"])}
    mpps = {t: float(c["mpp"][i]) for i, t in enumerate(c["ids"])}
    pres = {t: float(c["presence"][i]) for i, t in enumerate(c["ids"])}
    present = {t: c["present"][i] for i, t in enumerate(c["ids"])} if c["present"] is not None else None
    return probs_to_lines(probs, mpps, post, workers=6, presence=pres, margin=margin, present=present), mpps


def mean_dist(a, b):
    ma, mb = draw_mask(a, 256, 256), draw_mask(b, 256, 256)
    if not ma.any() or not mb.any():
        return 1e9, 0
    d = ndimage.distance_transform_edt(~mb)[ma]
    near = d <= 12
    return (float(d[near].mean()) if near.any() else 1e9), int(near.sum())


def draw(img, lines, colour, width):
    for ln in lines:
        pts = np.round(np.asarray(ln, dtype=np.float64) * K * 8).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], False, colour, width, cv2.LINE_AA, 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiles", nargs="*", default=[])
    ap.add_argument("--count", type=int, default=3)
    args = ap.parse_args()
    post = PostCfg.from_dict(yaml.safe_load(open(Path(__file__).resolve().parents[1] / "configs" / "post_ctx_v4.yaml")))
    labels = {r["ID"]: parse_lines(r.get("geometry")) for r in read_rows(DATA / "zindi" / "Train.csv", ("ID",))}
    preds, mpps = {}, None
    for name, run, _ in RUNS:
        preds[name], mpps = lines_of(DATA / "runs" / "pod" / run / "val_ctx_best.npz", post)
    first = preds[RUNS[0][0]]
    inside = interior_tiles(first, read_layout(DATA / "eda" / "layout.csv"), read_folds(DATA / "zindi" / "folds_spatial.csv")[0])
    picks = list(args.tiles)
    if not picks:
        scored = []
        for t in first:
            if not inside[t] or not labels[t] or any(not preds[n][t] for n, _, _ in RUNS):
                continue
            a, b, c = (preds[n][t] for n, _, _ in RUNS)
            mm = max(mean_dist(a, b)[0], mean_dist(a, c)[0], mean_dist(b, c)[0])
            ml, n_px = mean_dist(a, labels[t])
            if mm <= 1.5 and 3.0 <= ml <= 7.0 and n_px >= 250:
                scored.append((n_px, t, mm, ml))
        scored.sort(reverse=True)
        picks = [t for _, t, _, _ in scored[:args.count]]
        for n_px, t, mm, ml in scored[:args.count]:
            print(f"{t}: models within {mm:.1f} px of each other, label {ml:.1f} px ({ml * mpps[t]:.1f} m) away, {n_px} px of road")
    cells = []
    for t in picks:
        img = cv2.resize(imread_rgb(DATA / "zindi" / "images" / f"{t}.png"), (256 * K, 256 * K), interpolation=cv2.INTER_CUBIC)
        plain = img.copy()
        over = (img * 0.72).astype(np.uint8)
        draw(over, labels[t], LABEL, 3)
        for name, _, colour in RUNS:
            draw(over, preds[name][t], colour, 2)
        cv2.putText(plain, t, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        cells.append(np.concatenate([plain, np.full((256 * K, 8, 3), 255, np.uint8), over], 1))
    legend = np.full((64, cells[0].shape[1], 3), 34, np.uint8)        # dark strip: the label is drawn in white
    x = 16
    for name, colour in [("OSM label", LABEL)] + [(n, c) for n, _, c in RUNS]:
        cv2.line(legend, (x, 32), (x + 60, 32), colour, 5, cv2.LINE_AA)
        cv2.putText(legend, name, (x + 72, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (235, 235, 235), 2, cv2.LINE_AA)
        x += 72 + 22 * len(name) + 40
    rows = [legend]
    for c in cells:
        rows += [c, np.full((8, c.shape[1], 3), 255, np.uint8)]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.cvtColor(np.concatenate(rows[:-1], 0), cv2.COLOR_RGB2BGR))
    print(f"{out}: {len(cells)} tiles")


if __name__ == "__main__":
    main()
