"""Turn an external georeferenced image + OSM roads into competition-style training tiles.

    python tools/make_external_tiles.py --image ortho.tif --roads roads.geojson --out DATA/external/dar_es_salaam \
        [--name dar] [--max-empty 0.6] [--min-valid 0.98]

Mimics the competition data exactly (docs/SCORER_NOTES.md section 3):
  - tiles are zoom-19 web-mercator slippy tiles, 256 x 256 px (0.2986 * cos(latitude) m per pixel on the ground);
  - labels are every OSM line with a `highway` tag (no filtering by value), clipped to the tile, WKT in tile pixel
    coordinates (corner origin, x = column, y = row), rounded to 0.01 px, `MULTILINESTRING EMPTY` when nothing is left;
  - the CSV has the columns of Train.csv (ID, geometry, metres_per_pixel), images go to <out>/images/<ID>.png.
Tiles with less than --min-valid imagery (nodata / alpha) are skipped. --max-empty caps the share of road-free tiles.

--roads: GeoJSON (lon/lat) of OSM ways with a `highway` property, e.g. exported with
  `osmium tags-filter extract.osm.pbf w/highway -o hw.osm.pbf && ogr2ogr -f GeoJSON roads.geojson hw.osm.pbf lines`.
Nothing is downloaded here; getting the image and the OSM extract is a separate, deliberate step.

RULES: never use imagery or OSM inside the test areas (docs/SCORER_NOTES.md section 3 lists the boxes);
the script refuses tiles that intersect them.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_bounds as transform_from_bounds
from rasterio.warp import reproject, transform_bounds
from pyproj import Transformer
from shapely.geometry import LineString, MultiLineString, box, shape
from shapely.strtree import STRtree

ZOOM = 19
ORIGIN = 20037508.342789244                    # half the web-mercator world width, metres
TILE_M = 2 * ORIGIN / 2 ** ZOOM                # tile width in mercator metres at zoom 19 (256 px)
TEST_BOXES = {                                 # lon_min, lat_min, lon_max, lat_max of the competition's test projects
    "freetown": (-13.2983, 8.3983, -13.1266, 8.4989),
    "nairobi": (36.8749, -1.2544, 36.9017, -1.2386),
    "stellenbosch": (18.8340, -33.9268, 18.8512, -33.9132),
}
GUARD_DEG = 0.05                                # keep well away from them (about 5 km)


def tile_bounds(x: int, y: int):
    left = -ORIGIN + x * TILE_M
    top = ORIGIN - y * TILE_M
    return left, top - TILE_M, left + TILE_M, top


def wkt(lines) -> str:
    parts = []
    for ln in lines:
        pts = np.round(np.asarray(ln, dtype=np.float64), 2)
        if len(pts) >= 2 and np.any(np.abs(np.diff(pts, axis=0)) > 0):
            parts.append("(" + ", ".join(f"{p[0]:g} {p[1]:g}" for p in pts) + ")")
    return "MULTILINESTRING EMPTY" if not parts else "MULTILINESTRING (" + ", ".join(parts) + ")"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--roads", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="ext")
    ap.add_argument("--min-valid", type=float, default=0.98)
    ap.add_argument("--max-empty", type=float, default=0.6, help="largest share of road-free tiles kept")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    to_merc = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    to_lonlat = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)
    feats = json.loads(Path(args.roads).read_text())["features"]
    roads = []
    for f in feats:
        props = f.get("properties") or {}
        if not props.get("highway"):
            continue
        g = shape(f["geometry"])
        parts = [g] if isinstance(g, LineString) else list(g.geoms) if isinstance(g, MultiLineString) else []
        for p in parts:
            xs, ys = to_merc.transform(*np.asarray(p.coords).T[:2])
            roads.append(LineString(np.stack([xs, ys], 1)))
    tree = STRtree(roads)
    print(f"{len(roads)} highway lines")

    rng = np.random.default_rng(args.seed)
    kept, empty, skipped_test = [], [], 0
    with rasterio.open(args.image) as src:
        left, bottom, right, top = transform_bounds(src.crs, "EPSG:3857", *src.bounds)
        bands = list(range(1, min(src.count, 4) + 1))
        x0, x1 = int((left + ORIGIN) // TILE_M), int((right + ORIGIN) // TILE_M)
        y0, y1 = int((ORIGIN - top) // TILE_M), int((ORIGIN - bottom) // TILE_M)
        print(f"tile grid x {x0}..{x1}, y {y0}..{y1}")
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                b = tile_bounds(x, y)
                lon_c, lat_c = to_lonlat.transform((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
                if any(bx[0] - GUARD_DEG <= lon_c <= bx[2] + GUARD_DEG and bx[1] - GUARD_DEG <= lat_c <= bx[3] + GUARD_DEG
                       for bx in TEST_BOXES.values()):
                    skipped_test += 1
                    continue
                data = np.zeros((len(bands), 256, 256), dtype=src.dtypes[0])
                reproject(source=rasterio.band(src, bands), destination=data, src_transform=src.transform, src_crs=src.crs,
                          src_nodata=src.nodata, dst_transform=transform_from_bounds(*b, 256, 256), dst_crs="EPSG:3857",
                          dst_nodata=0, resampling=Resampling.average)   # drone mosaics are 3-7 cm: average, not bilinear, to avoid aliasing
                rgb = np.moveaxis(data[:3], 0, -1)
                valid = (data[3] > 0) if len(bands) >= 4 else (rgb.max(-1) > 0)
                if valid.mean() < args.min_valid:
                    continue
                if rgb.dtype != np.uint8:
                    rgb = np.clip(rgb.astype(np.float32) / max(float(np.percentile(rgb, 99.5)), 1.0) * 255, 0, 255).astype(np.uint8)
                frame = box(*b)
                lines = []
                for i in tree.query(frame):
                    g = roads[int(i)].intersection(frame)
                    for part in ([g] if isinstance(g, LineString) else getattr(g, "geoms", [])):
                        if isinstance(part, LineString) and part.length > 0:
                            c = np.asarray(part.coords)
                            lines.append(np.stack([(c[:, 0] - b[0]) / TILE_M * 256, (b[3] - c[:, 1]) / TILE_M * 256], 1))
                tid = f"{args.name}_{x}_{y}"
                mpp = TILE_M / 256 * math.cos(math.radians(lat_c))
                rec = (tid, wkt(lines), f"{mpp:.4f}", rgb)
                (kept if lines else empty).append(rec)
    n_empty = min(len(empty), int(args.max_empty / max(1e-9, 1 - args.max_empty) * len(kept)))
    chosen = kept + [empty[i] for i in rng.permutation(len(empty))[:n_empty]]
    with (out / "Train.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["ID", "geometry", "metres_per_pixel"])
        for tid, geom, mpp, rgb in chosen:
            cv2.imwrite(str(out / "images" / f"{tid}.png"), rgb[..., ::-1])
            w.writerow([tid, geom, mpp])
    print(f"wrote {len(chosen)} tiles ({len(kept)} with roads, {n_empty} empty of {len(empty)}); "
          f"{skipped_test} tiles refused near the test areas -> {out}")


if __name__ == "__main__":
    main()
