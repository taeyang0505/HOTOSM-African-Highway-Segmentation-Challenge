"""OSM highway lines for OpenAerialMap images, read from country extracts instead of the Overpass API.

    python -I tools/osm_highways.py --queue DATA/external/queue.txt --pbf-dir DATA/external/osm --out DATA/external

queue.txt: one "<OpenAerialMap id> <name>" per line; the name's prefix picks the country extract (PREFIX below).
For each image the lines with a `highway` tag inside its bounding box are written to <out>/<name>/osm_ways.json in the
shape tools/fetch_oam_tiles.py caches (Overpass `out geom` elements), so that tool then only fetches image tiles.

Why not Overpass: on 2026-12-01 every public Overpass server either timed out or returned nothing for an hour.
The extracts are the same OpenStreetMap data (ODbL 1.0), from https://download.geofabrik.de/africa/<country>-latest.osm.pbf.
Reader: GDAL's OSM driver through pyogrio (`lines` layer = every way that is not an area).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import pyogrio

PREFIX = {"dar": "tanzania", "zan": "tanzania", "mwz": "tanzania", "buk": "tanzania", "map": "mozambique", "bei": "mozambique",
          "acc": "ghana", "bla": "malawi", "mon": "liberia", "bo": "sierra-leone", "bke": "ivory-coast", "nga": "cameroon",
          "dla": "cameroon"}
# the competition's test areas (lon_min, lat_min, lon_max, lat_max): OSM lines are never read near them (5 km guard)
TEST_BOXES = ((-13.2983, 8.3983, -13.1266, 8.4989), (36.8749, -1.2544, 36.9017, -1.2386), (18.8340, -33.9268, 18.8512, -33.9132))
GUARD_DEG = 0.05
UA = {"User-Agent": "road-dataset-builder/0.1 (research)"}


def meta(oam_id: str) -> dict:
    for k in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(f"https://api.openaerialmap.org/meta/{oam_id}", headers=UA), timeout=60) as r:
                m = json.loads(r.read())
                return m.get("results", m)
        except Exception:                               # noqa: BLE001 - network: retry
            time.sleep(3 * (k + 1))
    raise SystemExit(f"no metadata for {oam_id}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", required=True)
    ap.add_argument("--pbf-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    for line in Path(args.queue).read_text().splitlines():
        if not line.strip():
            continue
        oam_id, name = line.split()
        target = out / name / "osm_ways.json"
        if target.is_file():
            print(f"{name}: already there", flush=True)
            continue
        country = PREFIX.get(name.split("_")[0])
        pbf = Path(args.pbf_dir) / f"{country}-latest.osm.pbf"
        if country is None or not pbf.is_file():
            print(f"{name}: no extract ({pbf.name})", flush=True)
            continue
        lon0, lat0, lon1, lat1 = meta(oam_id)["bbox"]
        if any(not (lon1 < a - GUARD_DEG or lon0 > c + GUARD_DEG or lat1 < b - GUARD_DEG or lat0 > d + GUARD_DEG) for a, b, c, d in TEST_BOXES):
            print(f"{name}: bbox touches a test area - refused", flush=True)
            continue
        t0 = time.time()
        df = pyogrio.read_dataframe(pbf, layer="lines", bbox=(lon0, lat0, lon1, lat1), where="highway IS NOT NULL",
                                    columns=["osm_id", "highway"])
        ways = []
        for osm_id, highway, geom in zip(df["osm_id"], df["highway"], df.geometry):
            parts = [geom] if geom.geom_type == "LineString" else list(getattr(geom, "geoms", []))
            for part in parts:
                ways.append({"type": "way", "id": f"{osm_id}" if len(parts) == 1 else f"{osm_id}_{len(ways)}", "highway": highway,
                             "geometry": [{"lon": float(x), "lat": float(y)} for x, y in part.coords]})
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(ways))
        (target.parent / "OSM_SOURCE.json").write_text(json.dumps({
            "source": f"https://download.geofabrik.de/africa/{country}-latest.osm.pbf", "file_bytes": pbf.stat().st_size,
            "file_modified": time.strftime("%Y-%m-%d %H:%M", time.localtime(pbf.stat().st_mtime)),
            "licence": "OpenStreetMap contributors, ODbL 1.0", "bbox": [lon0, lat0, lon1, lat1], "ways": len(ways)}, indent=2))
        print(f"{name}: {len(ways)} highway lines ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
