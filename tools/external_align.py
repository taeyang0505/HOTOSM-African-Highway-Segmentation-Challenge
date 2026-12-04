"""Move the OSM lines of an external area onto its imagery (coarse alignment), using a competition model's predictions.

    python -I tools/external_align.py --area DATA/external/map_jardim [--reach 100] [--window 3]

Why: drone mosaics on OpenAerialMap are often georeferenced without ground control, so the whole image (or parts of
it) sits 5-20 m beside OpenStreetMap. tools/align_labels.py only handles the 1-4 m offsets inside the competition data.

How: for every tile, the model's wide road-probability map (probs_qa.npz from tools/external_qa.py) is correlated with
the area's OSM lines drawn on a window `reach` px larger on every side (half resolution, zero-mean). The correlation
maps of the tiles within `window` tiles are added up, so each tile gets the shift its neighbourhood agrees on (a smooth
field: mosaics bend slowly), and a tile whose neighbourhood shows no clear peak takes the area's overall shift.
The lines are then moved by that shift and cut to the tile again (from osm_ways.json, so nothing is lost at the frame).

Writes <area>/Train_coarse.csv (same columns as Train.csv), <area>/shift_field.csv (ID, dx_m, dy_m, peak z-score) and
prints the agreement with the predictions before and after. The original Train.csv is kept.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy import ndimage
from shapely.geometry import LineString, box
from shapely.strtree import STRtree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from external_qa import tile_qa, write_qa  # noqa: E402
from hotroad.infer import load_probs  # noqa: E402
from hotroad.io import lines_to_wkt, parse_lines, read_rows  # noqa: E402
from hotroad.postprocess import PostCfg, probs_to_lines  # noqa: E402
from hotroad.scorer_raster import draw_mask  # noqa: E402

Z = 19
NEAR_M = 4.0


def global_px(lon: float, lat: float):
    n = 2 ** Z * 256
    return (lon + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n


def coverage(lines, labels, mpps):
    """(share of predicted length with a label within 4 m, share of labelled length with a prediction within 4 m)."""
    tot = np.zeros(4)
    for t in lines:
        pm, rm = draw_mask(lines[t], 256, 256), draw_mask(labels[t], 256, 256)
        near = NEAR_M / mpps[t]
        if pm.any() and rm.any():
            tot[0] += (ndimage.distance_transform_edt(~rm)[pm] <= near).sum()
            tot[2] += (ndimage.distance_transform_edt(~pm)[rm] <= near).sum()
        tot[1] += pm.sum()
        tot[3] += rm.sum()
    return tot[0] / max(tot[1], 1), tot[2] / max(tot[3], 1)


def clip_to_tile(tree, ways, ox: float, oy: float, dx: float, dy: float):
    """OSM lines moved by (-dx, -dy) px, cut to the tile whose corner is (ox, oy); tile pixel coordinates."""
    frame = box(ox + dx, oy + dy, ox + dx + 256, oy + dy + 256)       # same as moving the lines the other way
    out = []
    for i in tree.query(frame):
        g = ways[int(i)].intersection(frame)
        for part in ([g] if isinstance(g, LineString) else getattr(g, "geoms", [])):
            if isinstance(part, LineString) and part.length > 0:
                out.append(np.asarray(part.coords) - (ox + dx, oy + dy))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", required=True)
    ap.add_argument("--reach", type=int, default=100, help="largest shift searched, px (about 30 m)")
    ap.add_argument("--window", type=int, default=3, help="tiles on each side whose correlation is pooled")
    ap.add_argument("--min-z", type=float, default=6.0, help="a neighbourhood peak below this z-score falls back to the area's shift")
    ap.add_argument("--post", default=str(Path(__file__).resolve().parents[1] / "configs" / "post_v2.yaml"))
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    area = Path(args.area)
    c = load_probs(area / "probs_qa.npz")
    ids = c["ids"]
    mpps = {t: float(c["mpp"][i]) for i, t in enumerate(ids)}
    xy = {t: tuple(int(v) for v in t.rsplit("_", 2)[1:]) for t in ids}
    ways = []
    for w in json.loads((area / "osm_ways.json").read_text()):
        pts = [global_px(g["lon"], g["lat"]) for g in w["geometry"]]
        if len(pts) > 1:
            ways.append(LineString(pts))
    tree = STRtree(ways)
    R, half = int(args.reach), int(args.reach) // 2
    size = 256 + 2 * R

    # ---- one correlation map per tile (half resolution: steps of 2 px) ----------
    corr = {}
    for i, t in enumerate(ids):
        ox, oy = xy[t][0] * 256, xy[t][1] * 256
        canvas = np.zeros((size, size), np.uint8)
        frame = box(ox - R, oy - R, ox + 256 + R, oy + 256 + R)
        for k in tree.query(frame):
            pts = np.round((np.asarray(ways[int(k)].coords) - (ox - R, oy - R)) * 8).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [pts], False, 255, 3, cv2.LINE_AA, 3)
        if not canvas.any():
            continue
        pred = c["probs"][i][0].astype(np.float32) / 255.0
        if pred.max() < 0.3:
            continue
        small_c = cv2.resize(canvas.astype(np.float32) / 255.0, (size // 2, size // 2), interpolation=cv2.INTER_AREA)
        small_p = cv2.resize(pred, (128, 128), interpolation=cv2.INTER_AREA)
        corr[xy[t]] = cv2.matchTemplate(small_c, small_p, cv2.TM_CCOEFF)        # (2 * half + 1) squared
    if not corr:
        raise SystemExit("no tile has both predicted roads and OSM lines")

    def peak(m):
        k = int(m.argmax())
        py, px = divmod(k, m.shape[1])
        z = float((m[py, px] - m.mean()) / max(m.std(), 1e-9))
        return (px - half) * 2.0, (py - half) * 2.0, z                           # shift of the lines against the imagery, px

    total = sum(corr.values())
    gdx, gdy, gz = peak(total)
    print(f"{area.name}: area shift ({gdx:+.0f}, {gdy:+.0f}) px = ({gdx * np.mean(list(mpps.values())):+.1f}, "
          f"{gdy * np.mean(list(mpps.values())):+.1f}) m, peak z {gz:.1f}, {len(corr)} of {len(ids)} tiles carry signal")
    shifts, used_local = {}, 0
    k = int(args.window)
    for t in ids:
        x, y = xy[t]
        pool = [corr[(x + a, y + b)] for a in range(-k, k + 1) for b in range(-k, k + 1) if (x + a, y + b) in corr]
        if len(pool) >= 4:
            dx, dy, z = peak(sum(pool))
            if z >= args.min_z and math.hypot(dx - gdx, dy - gdy) <= 40:
                shifts[t] = (dx, dy, z)
                used_local += 1
                continue
        shifts[t] = (gdx, gdy, gz)
    local = np.array([shifts[t][:2] for t in ids])
    print(f"  neighbourhood shifts used for {used_local} tiles; spread of the field: dx {local[:, 0].min():+.0f}..{local[:, 0].max():+.0f} px, "
          f"dy {local[:, 1].min():+.0f}..{local[:, 1].max():+.0f} px")

    # ---- move the lines, cut them to the tiles again ---------------------------
    old = {r["ID"]: parse_lines(r.get("geometry")) for r in read_rows(area / "Train.csv", ("ID",))}
    new = {t: clip_to_tile(tree, ways, xy[t][0] * 256, xy[t][1] * 256, shifts[t][0], shifts[t][1]) for t in ids}
    with (area / "Train_coarse.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["ID", "geometry", "metres_per_pixel"])
        for t in ids:
            w.writerow([t, lines_to_wkt(new[t]), f"{mpps[t]:.4f}"])
    with (area / "shift_field.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["ID", "dx_m", "dy_m", "peak_z"])
        for t in ids:
            w.writerow([t, f"{shifts[t][0] * mpps[t]:.2f}", f"{shifts[t][1] * mpps[t]:.2f}", f"{shifts[t][2]:.1f}"])

    post = replace(PostCfg.from_dict(yaml.safe_load(open(args.post))), city_shift_m={})
    probs = {t: c["probs"][i] for i, t in enumerate(ids)}
    pres = {t: float(c["presence"][i]) for i, t in enumerate(ids)}
    lines = probs_to_lines(probs, mpps, post, workers=args.workers, presence=pres)
    rows0, tot0, _ = tile_qa(lines, old, mpps)
    rows1, tot1, _ = tile_qa(lines, new, mpps)
    p0, r0, p1, r1 = tot0[2] / max(tot0[3], 1), tot0[4] / max(tot0[5], 1), tot1[2] / max(tot1[3], 1), tot1[4] / max(tot1[5], 1)
    moved = float(np.hypot(gdx, gdy) * np.mean(list(mpps.values())))
    # the moved lines are used when the search found a real offset: clearly more of the prediction lands on a label
    use = bool((p1 + r1) - (p0 + r0) >= 0.04 and moved >= 1.0)
    write_qa(area / "qa_final.csv", rows1 if use else rows0)
    (area / "ALIGN.json").write_text(json.dumps({
        "area_shift_m": [round(gdx * float(np.mean(list(mpps.values()))), 2), round(gdy * float(np.mean(list(mpps.values()))), 2)],
        "peak_z": round(gz, 1), "tiles_with_local_shift": used_local, "p_cov": [round(p0, 3), round(p1, 3)], "r_cov": [round(r0, 3), round(r1, 3)],
        "use_coarse": use, "labels": "Train_coarse.csv" if use else "Train.csv"}, indent=2))
    print(f"  agreement with the model's lines: predicted length on a label {p0:.2f} -> {p1:.2f}, labelled length found {r0:.2f} -> {r1:.2f}"
          f"  => {'moved lines used' if use else 'original lines kept'}")


if __name__ == "__main__":
    main()
