"""Whose position error is it? Distance between the lines of two different models vs distance of each to the label.

Fold 0, context caches, same post-processing. For every pixel of line set A that has line set B within 12 px:
the distance to B (px, and metres with the tile's pixel size). If two independently trained models agree with each
other much better than with the label, the remaining offset is the label's and cannot be corrected."""
import sys
from pathlib import Path
import numpy as np
import yaml
from scipy import ndimage
ROOT = Path("/Users/hongtaeyang/Desktop/대회/HOTOSM")
sys.path.insert(0, str(ROOT))
from hotroad.infer import load_probs
from hotroad.io import parse_lines, read_rows
from hotroad.postprocess import PostCfg, probs_to_lines
from hotroad.scorer_raster import draw_mask
from hotroad.testlike import interior_tiles, read_folds, read_layout

D = Path.home() / "대회_data" / "HOTOSM"


def lines_of(path, post, inside_only=None):
    c = load_probs(path); margin = int(c["margin"])
    probs = {t: c["probs"][i] for i, t in enumerate(c["ids"])}
    mpps = {t: float(c["mpp"][i]) for i, t in enumerate(c["ids"])}
    pres = {t: float(c["presence"][i]) for i, t in enumerate(c["ids"])}
    present = {t: c["present"][i] for i, t in enumerate(c["ids"])} if c["present"] is not None else None
    return probs_to_lines(probs, mpps, post, workers=6, presence=pres, margin=margin, present=present), mpps


def dist_stats(a_lines, b_lines, mpps, keep, reach=12.0):
    out = []
    for t in keep:
        if not a_lines.get(t) or not b_lines.get(t):
            continue
        a, b = draw_mask(a_lines[t], 256, 256), draw_mask(b_lines[t], 256, 256)
        if not a.any() or not b.any():
            continue
        d = ndimage.distance_transform_edt(~b)[a]
        d = d[d <= reach]
        out.append(np.c_[d, np.full(len(d), mpps[t])])
    x = np.vstack(out)
    return x[:, 0], x[:, 0] * x[:, 1]


def main():
    post = PostCfg.from_dict(yaml.safe_load(open(ROOT / "configs" / "post_ctx_v4.yaml")))
    labels = {r["ID"]: parse_lines(r.get("geometry")) for r in read_rows(D / "zindi" / "Train.csv", ("ID",))}
    runs = {"ConvNeXt-tiny": "w1_base_f0", "ConvNeXt-tiny seed 2": "w1_base_seed2_f0", "SAM 2 Hiera-B+": "w1_hiera_bp_t_f0",
            "DINOv2 ViT-B": "w1_dinov2_b_t_f0"}
    lines, mpps = {}, None
    for name, run in runs.items():
        path = D / "runs" / "pod" / run / "val_ctx_best.npz"
        if not path.is_file():
            print("missing", path); continue
        lines[name], mpps = lines_of(path, post)
    ens = D / "runs" / "ens_f0_BRHV_1121.npz"
    if ens.is_file():
        lines["ensemble (sub09 mix)"], _ = lines_of(ens, post)
    first = next(iter(lines.values()))
    inside = interior_tiles(first, read_layout(D / "eda" / "layout.csv"), read_folds(D / "zindi" / "folds_spatial.csv")[0])
    keep = [t for t in first if inside[t]]
    refs = {t: labels[t] for t in keep}
    print(f"{len(keep)} fold-0 tiles. Distance from the first line set to the second where both exist (within 12 px):")
    print(f"{'pair':52s} {'median px':>9s} {'mean px':>8s} {'<=4px':>7s} {'median m':>9s} {'rms m':>7s}")
    def show(n1, l1, n2, l2):
        px, m = dist_stats(l1, l2, mpps, keep)
        print(f"{n1 + '  ->  ' + n2:52s} {np.median(px):9.2f} {px.mean():8.2f} {100 * (px <= 4).mean():6.1f}% {np.median(m):9.2f} {np.sqrt((m ** 2).mean()):7.2f}")
    names = list(lines)
    for n in names:
        show(n, lines[n], "label", refs)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            show(names[i], lines[names[i]], names[j], lines[names[j]])


if __name__ == "__main__":
    main()
