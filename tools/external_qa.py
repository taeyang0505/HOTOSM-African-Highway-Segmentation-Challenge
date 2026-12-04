"""Check external tiles (tools/fetch_oam_tiles.py output) with a competition model: are the OSM labels as complete
and as well placed as the competition's?

    python -I tools/external_qa.py --ext DATA/external --ckpt f1/best.pt f2/best.pt --post configs/post_v2.yaml

For every area folder with a Train.csv: predict the tiles (tile-only, flip TTA; cached in <area>/probs_qa.npz), turn
the maps into lines, and compare with the area's OSM lines. Written to <area>/qa.csv, one row per tile:
  pred_m, label_m   predicted / labelled road length
  p_cov             share of the predicted length that has a label within 4 m  (low = roads the mappers left out)
  r_cov             share of the labelled length that has a prediction within 4 m (low = labels the model cannot see)
and printed per area with the mean vector from predicted to labelled lines (a constant georeferencing offset).
Reference values on the competition's own tiles (out-of-fold): p_cov about 0.81, r_cov about 0.81.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.infer import load_probs  # noqa: E402
from hotroad.io import parse_lines, read_rows  # noqa: E402
from hotroad.postprocess import PostCfg, probs_to_lines  # noqa: E402
from hotroad.scorer_raster import draw_mask  # noqa: E402

NEAR_M = 4.0


def tile_qa(lines: dict, labels: dict, mpps: dict):
    """Per tile (ID, pred_m, label_m, p_cov, r_cov), the totals behind the area's p_cov / r_cov, and the mean vector (m)
    from predicted to labelled line pixels that lie within 4 m of each other."""
    rows, tot, vec, n_vec = [], np.zeros(6), np.zeros(2), 0
    for t in lines:
        pm, rm = draw_mask(lines[t], 256, 256), draw_mask(labels.get(t, []), 256, 256)
        near = NEAR_M / mpps[t]
        p_hit = r_hit = 0
        if pm.any() and rm.any():
            d_ref, idx = ndimage.distance_transform_edt(~rm, return_indices=True)
            ok = pm & (d_ref <= near)
            p_hit = int(ok.sum())
            r_hit = int((ndimage.distance_transform_edt(~pm)[rm] <= near).sum())
            yy, xx = np.nonzero(ok)
            vec += np.array([(idx[1][yy, xx] - xx).sum(), (idx[0][yy, xx] - yy).sum()]) * mpps[t]
            n_vec += len(yy)
        n_p, n_r = int(pm.sum()), int(rm.sum())
        rows.append((t, round(n_p * mpps[t], 1), round(n_r * mpps[t], 1), round(p_hit / n_p, 3) if n_p else "", round(r_hit / n_r, 3) if n_r else ""))
        tot += [n_p * mpps[t], n_r * mpps[t], p_hit, n_p, r_hit, n_r]
    return rows, tot, vec / max(n_vec, 1)


def write_qa(path, rows) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["ID", "pred_m", "label_m", "p_cov", "r_cov"])
        w.writerows(rows)


def predicted_lines(area: Path, post, workers: int = 6):
    """Lines of the cached predictions of an area (probs_qa.npz) and the tiles' pixel sizes."""
    c = load_probs(area / "probs_qa.npz")
    probs = {t: c["probs"][i] for i, t in enumerate(c["ids"])}
    mpps = {t: float(c["mpp"][i]) for i, t in enumerate(c["ids"])}
    pres = {t: float(c["presence"][i]) for i, t in enumerate(c["ids"])}
    return probs_to_lines(probs, mpps, post, workers=workers, presence=pres), mpps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext", required=True)
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--areas", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--skip-done", action="store_true", help="leave areas that already have qa.csv alone")
    args = ap.parse_args()
    post = replace(PostCfg.from_dict(yaml.safe_load(open(args.post))), city_shift_m={})
    root = Path(args.ext)
    areas = [root / a for a in args.areas] or sorted(p for p in root.iterdir() if (p / "Train.csv").is_file())
    print(f"{'area':18s} {'tiles':>6s} {'label km':>9s} {'pred km':>8s} {'p_cov':>6s} {'r_cov':>6s} {'offset m (dx, dy)':>18s} {'tiles p_cov>=0.6':>17s}")
    for area in areas:
        cache = area / "probs_qa.npz"
        if not args.redo and cache.is_file() and (area / "qa.csv").is_file() and args.skip_done:
            continue
        if args.redo or not cache.is_file():
            cmd = [sys.executable, "-I", str(Path(__file__).resolve().parent / "infer.py"), "--ckpt", *args.ckpt, "--data-dir", str(area),
                   "--csv", "Train.csv", "--out", str(cache), "--tta", "flip", "--workers", "4"]
            done = subprocess.run(cmd, capture_output=True, text=True)
            if done.returncode != 0:
                print(f"{area.name}: inference failed\n{done.stderr[-800:]}")
                continue
        lines, mpps = predicted_lines(area, post, args.workers)
        labels = {r["ID"]: parse_lines(r.get("geometry")) for r in read_rows(area / "Train.csv", ("ID",))}
        rows, tot, shift = tile_qa(lines, labels, mpps)
        write_qa(area / "qa.csv", rows)
        good = sum(1 for r in rows if r[3] != "" and r[3] >= 0.6)
        print(f"{area.name:18s} {len(rows):6d} {tot[1] / 1000:9.1f} {tot[0] / 1000:8.1f} {tot[2] / max(tot[3], 1):6.2f} {tot[4] / max(tot[5], 1):6.2f} "
              f"{f'({shift[0]:+.2f}, {shift[1]:+.2f})':>18s} {good:10d} of {sum(1 for r in rows if r[3] != ''):d}", flush=True)


if __name__ == "__main__":
    main()
