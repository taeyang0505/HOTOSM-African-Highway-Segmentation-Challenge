"""Collect competition-style training tiles from an OpenAerialMap image + OpenStreetMap highways.

    python tools/fetch_oam_tiles.py --oam 6a7c3a93a45360fc942a70ec --name dar_msimbazi --out DATA/external/dar_msimbazi \
        [--bbox lon_min lat_min lon_max lat_max] [--limit 0] [--overlay 12]

Why tiles from the tile service and not the GeoTIFF: the competition tiles are zoom-19 web-mercator tiles of drone
mosaics, i.e. exactly what OAM's tiler serves; fetching only those is ~10x less data than the full-resolution file.

Output (same layout as the competition data, so data.extra can point at it):
  <out>/images/<ID>.png, <out>/Train.csv (ID, geometry, metres_per_pixel), <out>/SOURCE.json (licence, attribution, bbox).
Labels: every OSM way with a `highway` tag, clipped to the tile, WKT in tile pixels (corner origin), 0.01 px.
Tiles that are not fully covered by imagery are skipped (alpha, or more than 3% pure white / black fill). Test areas (Freetown/Western Area, Nairobi, Stellenbosch,
with a ~5 km guard) are refused, and the image's own licence must be CC-BY or CC-BY-SA (checked from OAM metadata).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import LineString, box

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_external_tiles import GUARD_DEG, TEST_BOXES, wkt  # noqa: E402

Z = 19
UA = {"User-Agent": "road-dataset-builder/0.1 (research)"}
OVERPASS = ["https://overpass.kumi.systems/api/interpreter", "https://overpass-api.de/api/interpreter",
            "https://maps.mail.ru/osm/tools/overpass/api/interpreter"]
_GOOD = [0]                                        # index of the mirror that answered last (tried first next time)
BLANK_MAX = 0.03                                  # largest share of pure white (or pure black) pixels in a kept tile
OK_LICENCES = ("CC-BY 4.0", "CC BY 4.0", "CC-BY-SA 4.0", "CC BY-SA 4.0", "CC-BY-4.0", "CC-BY-SA-4.0")


def get(url, data=None, tries=6, timeout=90):
    last = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:                    # noqa: BLE001 - network: retry with back-off
            last = e
            time.sleep(min(60, 2 ** k))
    raise last


def get_tile(url, patience_s=3600):
    """One image tile, or None when the server says there is none (an HTTP error status, three times in a row).

    A dropped connection is not "no tile": the request is repeated every 15 s for up to an hour, so a network
    outage pauses the download instead of leaving holes in the area."""
    import urllib.error
    waited, status_errors = 0, 0
    while True:
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as err:         # the server answered: 404 = outside the image
            status_errors += 1
            if err.code in (400, 403, 404, 410, 416) or status_errors >= 3:
                return None
            time.sleep(3)
        except Exception as err:                      # noqa: BLE001 - no answer at all: wait for the network
            waited += 15
            if waited > patience_s:
                raise err
            time.sleep(15)


def lonlat_to_tile(lon, lat):
    n = 2 ** Z
    return (lon + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n


def tile_to_lonlat(x, y):
    n = 2 ** Z
    return x / n * 360 - 180, math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))


def overpass_highways(s, w, n, e):
    """Every way with a highway tag in the box. Fails loudly: a server that answers 200 with a `remark`
    (query timed out / out of memory) returned an incomplete set, and incomplete labels are worse than none."""
    q = f'[out:json][timeout:120];way["highway"]({s},{w},{n},{e});out geom;'
    body = urllib.parse.urlencode({"data": q}).encode()
    last = None
    for attempt in range(5):
        for k in range(len(OVERPASS)):
            i = (_GOOD[0] + k) % len(OVERPASS)
            try:
                reply = json.loads(get(OVERPASS[i], body, tries=1, timeout=150))
                if reply.get("remark"):
                    raise RuntimeError(f"overpass remark: {reply['remark'][:120]}")
                _GOOD[0] = i
                return reply.get("elements", [])
            except Exception as err:              # noqa: BLE001 - try the next mirror
                last = err
        time.sleep(15 * (attempt + 1))
    raise last


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oam", required=True, help="OpenAerialMap image id (api.openaerialmap.org/meta/<id>)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bbox", nargs=4, type=float, help="lon_min lat_min lon_max lat_max (default: the image bbox)")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many kept tiles (0 = all)")
    ap.add_argument("--overlay", type=int, default=0, help="also write overlay.jpg with this many tiles (alignment check)")
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--taken", help="text file of 'x y' tile keys other images of the same city already supplied: those tiles "
                                    "are skipped and the tiles kept here are appended (one image per tile; run newest image first)")
    ap.add_argument("--osm-step", type=float, default=0.02, help="Overpass query size in degrees (about 2 km)")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    meta = json.loads(get(f"https://api.openaerialmap.org/meta/{args.oam}"))
    meta = meta.get("results", meta)
    licence = (meta.get("properties") or {}).get("license") or meta.get("license") or ""
    if licence.strip() not in OK_LICENCES:
        raise SystemExit(f"licence {licence!r} is not CC-BY / CC-BY-SA 4.0 - not usable")
    tms = meta["properties"]["tms"]
    lon0, lat0, lon1, lat1 = args.bbox or meta["bbox"]
    for name, (a, b, c, d) in TEST_BOXES.items():
        if not (lon1 < a - GUARD_DEG or lon0 > c + GUARD_DEG or lat1 < b - GUARD_DEG or lat0 > d + GUARD_DEG):
            raise SystemExit(f"bbox touches the {name} test area - refused")
    (out / "SOURCE.json").write_text(json.dumps({"oam_id": args.oam, "title": meta.get("title"), "provider": meta.get("provider"),
                                                 "licence": licence, "acquired": meta.get("acquisition_start"), "gsd_m": meta.get("gsd"),
                                                 "bbox": [lon0, lat0, lon1, lat1], "labels": "OpenStreetMap contributors, ODbL 1.0 (highway=*)",
                                                 "fetched": time.strftime("%Y-%m-%d %H:%M")}, indent=2))

    xa, ya = lonlat_to_tile(lon0, lat1)
    xb, yb = lonlat_to_tile(lon1, lat0)
    tiles = [(x, y) for y in range(int(ya), int(yb) + 1) for x in range(int(xa), int(xb) + 1)]
    taken = set()
    if args.taken and Path(args.taken).is_file():
        taken = {tuple(int(v) for v in ln.split()) for ln in Path(args.taken).read_text().split("\n") if ln.strip()}
        tiles = [t for t in tiles if t not in taken]
    print(f"{meta.get('title')}: {licence}, {len(tiles)} candidate z{Z} tiles", flush=True)

    # OSM highways in chunks (cached: a re-run only fetches tiles)
    osm_cache = out / "osm_ways.json"
    if osm_cache.is_file():
        ways = json.loads(osm_cache.read_text())
    else:
        step = args.osm_step
        boxes = []
        lat = lat0
        while lat < lat1:
            lon = lon0
            while lon < lon1:
                boxes.append((lat, lon, min(lat + step, lat1), min(lon + step, lon1)))
                lon += step
            lat += step
        ways = []
        with ThreadPoolExecutor(2) as pool:
            for k, part in enumerate(pool.map(lambda b: overpass_highways(*b), boxes)):
                ways += part
                print(f"  osm chunk {k + 1}/{len(boxes)}: {len(ways)} ways so far", flush=True)
        osm_cache.write_text(json.dumps(ways))
    seen, lines_px = set(), []
    n = 2 ** Z
    for w in ways:
        if w.get("id") in seen or not w.get("geometry"):
            continue
        seen.add(w["id"])
        pts = [lonlat_to_tile(g["lon"], g["lat"]) for g in w["geometry"]]
        if len(pts) > 1:
            lines_px.append(LineString(pts))          # in z19 tile units
    print(f"{len(lines_px)} OSM highway ways", flush=True)
    from shapely.strtree import STRtree
    tree = STRtree(lines_px)

    def fetch(xy):
        x, y = xy
        done = out / "images" / f"{args.name}_{x}_{y}.png"
        if done.is_file():                           # resumed run: the tile is already on disk
            img = cv2.imread(str(done), cv2.IMREAD_UNCHANGED)
            if img is not None:
                return xy, img
        b = get_tile(tms.format(z=Z, x=x, y=y))
        if not b:
            return xy, None
        return xy, cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_UNCHANGED)

    kept = []
    rows = []
    with ThreadPoolExecutor(args.threads) as pool:
        for (x, y), img in pool.map(fetch, tiles):
            if img is None or img.shape[0] < 2:
                continue
            if img.ndim == 3 and img.shape[2] == 4:
                valid = img[..., 3] > 0
                img = img[..., :3]
            else:
                valid = img.reshape(img.shape[0], img.shape[1], -1).max(-1) > 0
            if valid.mean() < 0.98:
                continue
            flat = img.reshape(img.shape[0], img.shape[1], -1)[..., :3]
            if (flat.min(-1) >= 254).mean() > BLANK_MAX or (flat.max(-1) <= 1).mean() > BLANK_MAX:
                continue                              # outside the image the tiler returns plain white (no alpha channel)
            img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA) if img.shape[0] != 256 else img
            frame = box(x, y, x + 1, y + 1)
            lines = []
            for i in tree.query(frame):
                g = lines_px[int(i)].intersection(frame)
                for part in ([g] if isinstance(g, LineString) else getattr(g, "geoms", [])):
                    if isinstance(part, LineString) and part.length > 0:
                        lines.append((np.asarray(part.coords) - (x, y)) * 256)
            lon_c, lat_c = tile_to_lonlat(x + 0.5, y + 0.5)
            mpp = 2 * 20037508.342789244 / n / 256 * math.cos(math.radians(lat_c))
            tid = f"{args.name}_{x}_{y}"
            cv2.imwrite(str(out / "images" / f"{tid}.png"), img)
            rows.append((tid, wkt(lines), f"{mpp:.4f}"))
            kept.append((tid, img, lines))
            if args.limit and len(rows) >= args.limit:
                break
    with (out / "Train.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["ID", "geometry", "metres_per_pixel"])
        w.writerows(rows)
    if args.taken:
        with open(args.taken, "a", encoding="utf-8") as fh:
            fh.writelines(f"{tid.rsplit('_', 2)[1]} {tid.rsplit('_', 2)[2]}\n" for tid, _, _ in rows)
    n_road = sum(1 for r in rows if r[1] != "MULTILINESTRING EMPTY")
    print(f"kept {len(rows)} tiles ({n_road} with roads) -> {out}", flush=True)
    if args.overlay:
        rng = np.random.default_rng(0)
        pick = [kept[i] for i in rng.permutation(len(kept)) if kept[i][2]][: args.overlay]
        cells = []
        for tid, img, lines in pick:
            o = img.copy()
            for ln in lines:
                cv2.polylines(o, [np.round(ln * 4).astype(np.int32).reshape(-1, 1, 2)], False, (0, 255, 255), 1, cv2.LINE_AA, 2)
            cells.append(np.concatenate([img, o], 1))
        rows_img = [np.concatenate(cells[i:i + 2], 1) for i in range(0, len(cells) - 1, 2)]
        if rows_img:
            cv2.imwrite(str(out / "overlay.jpg"), np.concatenate(rows_img, 0), [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    main()
