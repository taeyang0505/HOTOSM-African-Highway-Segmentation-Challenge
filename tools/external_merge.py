"""Put the checked external areas together as one training set in the competition's layout.

    python -I tools/external_merge.py --ext DATA/external --out DATA/external/_merged

Needs, per area folder: Train.csv (tools/fetch_oam_tiles.py), probs_qa.npz + qa.csv (tools/external_qa.py) and ALIGN.json +
qa_final.csv (tools/external_align.py). What goes in:
  areas   whose OSM lines cover at least --min-area-p of the road length the competition model predicts there
          (the competition's own tiles: about 0.81) - an area mapped more thinly teaches the model to leave roads out;
  tiles   except those where the model sees at least --unmapped-m metres of road and under --min-tile-p of it is mapped
          (a corner of the area nobody mapped), and except road-free tiles beyond --max-empty of the area's kept tiles.
Tiles whose label the model does not find stay: those are the roads we want it to learn.

Writes <out>/Train.csv (ID, geometry, metres_per_pixel, weight, area), <out>/Train_style.csv (the same for the areas
whose mapping detail is like the competition's, --style-r), <out>/layout.csv (grid position of every tile,
one component per area, for neighbourhood mosaics), <out>/images/ (links to the area folders) and <out>/SOURCES.csv
(image and label source and licence of every area - the attribution the licences ask for).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.io import read_rows, to_float  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-area-p", type=float, default=0.6)
    ap.add_argument("--min-tile-p", type=float, default=0.3)
    ap.add_argument("--unmapped-m", type=float, default=25.0)
    ap.add_argument("--max-empty", type=float, default=0.2)
    ap.add_argument("--style-r", type=float, default=0.6, help="Train_style.csv: only areas where the model finds at least this "
                    "share of the labelled length (areas mapped in much finer detail than the competition's are left out)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    root, out = Path(args.ext), Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    for old in (out / "images").iterdir():
        old.unlink()
    rng = np.random.default_rng(args.seed)
    rows_out, layout, sources, style = [], [], [], set()
    print(f"{'area':16s} {'tiles':>6s} {'p_cov':>6s} {'r_cov':>6s} {'shift m':>8s} {'kept':>6s} {'unmapped':>9s} {'empty cut':>10s}  note")
    areas = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(("_", "osm", "code")) and (p / "Train.csv").is_file())
    for k, area in enumerate(areas):
        base = read_rows(area / "Train.csv", ("ID",))
        if not base:
            continue
        if not (area / "ALIGN.json").is_file() or not (area / "qa_final.csv").is_file():
            print(f"{area.name:16s} {len(base):6d}  not checked yet - left out")
            continue
        align = json.loads((area / "ALIGN.json").read_text())
        labels = {r["ID"]: r for r in read_rows(area / align["labels"], ("ID",))}
        qa = {r["ID"]: r for r in read_rows(area / "qa_final.csv", ("ID",))}
        which = 1 if align["use_coarse"] else 0
        p_area, r_area = align["p_cov"][which], align["r_cov"][which]
        shift = float(np.hypot(*align["area_shift_m"])) if align["use_coarse"] else 0.0
        src = json.loads((area / "SOURCE.json").read_text())
        note = ""
        keep, unmapped, empties, cut_empty = [], 0, [], 0
        if p_area < args.min_area_p:
            note = "area left out: OSM too thin here"
        else:
            for r in base:
                q = qa.get(r["ID"])
                if q is None or r["ID"] not in labels:
                    continue
                pred_m, label_m, p_cov = to_float(q["pred_m"], 0.0), to_float(q["label_m"], 0.0), to_float(q["p_cov"], 0.0)
                if pred_m >= args.unmapped_m and p_cov < args.min_tile_p:
                    unmapped += 1
                elif label_m <= 0:
                    empties.append(r["ID"])
                else:
                    keep.append(r["ID"])
            room = int(args.max_empty / (1.0 - args.max_empty) * len(keep))
            order = rng.permutation(len(empties))
            cut_empty = max(0, len(empties) - room)
            keep += [empties[i] for i in order[:room]]
        for t in keep:
            x, y = (int(v) for v in t.rsplit("_", 2)[1:])
            rows_out.append([t, labels[t]["geometry"], labels[t]["metres_per_pixel"], "1.0", area.name])
            if r_area >= args.style_r:
                style.add(t)
            layout.append([t, 1000 + k, x, y, "train"])
            link = out / "images" / f"{t}.png"
            os.symlink(area / "images" / f"{t}.png", link)
        osm = json.loads((area / "OSM_SOURCE.json").read_text()) if (area / "OSM_SOURCE.json").is_file() else {}
        sources.append([area.name, src.get("oam_id"), src.get("title"), src.get("provider"), src.get("licence"), (src.get("acquired") or "")[:10],
                        len(base), len(keep), f"{p_area:.2f}", f"{r_area:.2f}", f"{shift:.1f}", osm.get("source", ""), "ODbL 1.0 (OpenStreetMap contributors)"])
        print(f"{area.name:16s} {len(base):6d} {p_area:6.2f} {r_area:6.2f} {shift:8.1f} {len(keep):6d} {unmapped:9d} {cut_empty:10d}  {note}")
    with (out / "Train.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["ID", "geometry", "metres_per_pixel", "weight", "area"])
        w.writerows(rows_out)
    with (out / "Train_style.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["ID", "geometry", "metres_per_pixel", "weight", "area"])
        w.writerows(r for r in rows_out if r[0] in style)
    with (out / "layout.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["ID", "component", "x", "y", "split"])
        w.writerows(layout)
    with (out / "SOURCES.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["area", "oam_id", "image_title", "image_provider", "image_licence", "acquired", "tiles_fetched", "tiles_used", "p_cov", "r_cov",
                    "label_shift_m", "label_source", "label_licence"])
        w.writerows(sources)
    with_road = sum(1 for r in rows_out if r[1] != "MULTILINESTRING EMPTY")
    print(f"\n{len(rows_out)} tiles ({with_road} with roads) from {sum(1 for s in sources if s[7])} areas -> {out}")
    print(f"Train_style.csv: {len(style)} tiles from the areas with r_cov >= {args.style_r}")


if __name__ == "__main__":
    main()
