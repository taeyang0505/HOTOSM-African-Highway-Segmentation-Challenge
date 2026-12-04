"""CSV / WKT / image I/O and submission checks.

Coordinate convention used everywhere in this package ("corner" convention):
(0, 0) is the top-left corner of the top-left pixel, x grows right, y grows down,
pixel (row r, col c) covers [c, c+1) x [r, r+1) and its centre is (c + 0.5, r + 0.5).
"""
from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from shapely import from_wkt

csv.field_size_limit(1 << 30)

Line = np.ndarray  # (N, 2) float64: x, y in tile pixel coordinates

SUBMISSION_COLUMNS = ("ID", "geometry", "metres_per_pixel")
EMPTY_WKT = "MULTILINESTRING EMPTY"


# ----------------------------------------------------------------------------
# CSV
# ----------------------------------------------------------------------------
def read_rows(path, required: Sequence[str] = ("ID",)) -> List[dict]:
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames or []
        missing = [c for c in required if c not in fields]
        if missing:
            raise ValueError(f"{path.name}: missing columns {missing}; found {fields}")
        rows = list(reader)
    ids = [r["ID"] for r in rows]
    if any(not i for i in ids) or len(ids) != len(set(ids)):
        raise ValueError(f"{path.name}: IDs must be unique and non-empty")
    return rows


def to_float(value, default: float = float("nan")) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return v if np.isfinite(v) else default


# ----------------------------------------------------------------------------
# WKT <-> coordinate arrays
# ----------------------------------------------------------------------------
def _drop_repeats(xy: np.ndarray) -> np.ndarray:
    if len(xy) < 2:
        return xy
    keep = np.r_[True, np.any(np.diff(xy, axis=0) != 0, axis=1)]
    return xy[keep]


def _collect(geom, out: List[Line]) -> None:
    if geom is None or geom.is_empty:
        return
    kind = geom.geom_type
    if kind in ("LineString", "LinearRing"):
        xy = _drop_repeats(np.asarray(geom.coords, dtype=np.float64)[:, :2])
        if len(xy) >= 2:
            out.append(xy)
    elif kind in ("MultiLineString", "GeometryCollection"):
        for part in geom.geoms:
            _collect(part, out)
    # points and polygons carry no centreline information and are ignored


def parse_lines(wkt, origin: str = "corner") -> List[Line]:
    """WKT (MULTI)LINESTRING -> list of (N, 2) arrays in the corner convention.

    origin="center" means the file stores integer coordinates at pixel centres,
    so half a pixel is added to bring them into the corner convention.
    """
    if wkt is None:
        return []
    text = str(wkt).strip()
    if not text or text.lower() == "nan" or text.upper().endswith("EMPTY"):
        return []
    out: List[Line] = []
    _collect(from_wkt(text), out)
    if origin == "center":
        out = [ln + 0.5 for ln in out]
    elif origin != "corner":
        raise ValueError(f"unknown origin {origin!r}")
    return out


def _fmt(v: float, nd: int) -> str:
    s = f"{v:.{nd}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def lines_to_wkt(lines: Sequence[Line], ndigits: int = 2, origin: str = "corner") -> str:
    """List of coordinate arrays -> 2D WKT MULTILINESTRING (always MULTI, as the rules require)."""
    shift = -0.5 if origin == "center" else 0.0
    parts = []
    for ln in lines:
        xy = _drop_repeats(np.round(np.asarray(ln, dtype=np.float64)[:, :2] + shift, ndigits))
        if len(xy) < 2:
            continue
        parts.append("(" + ", ".join(f"{_fmt(x, ndigits)} {_fmt(y, ndigits)}" for x, y in xy) + ")")
    if not parts:
        return EMPTY_WKT
    return "MULTILINESTRING (" + ", ".join(parts) + ")"


# ----------------------------------------------------------------------------
# images
# ----------------------------------------------------------------------------
_PACK = None        # (memory-mapped N x H x W x 3 uint8 array or None, {image stem: row})


def _image_pack():
    """Decoded tiles packed into .npy files by tools/pack_images.py, named by the environment variable
    HOTROAD_IMAGE_PACK (path without extension; several packs separated by the path separator ':').
    Decoding PNGs was 2/3 of the per-sample time of mosaic training (docs/STATUS.md); a pack holds exactly what
    imread_rgb returns, so results do not change. Returns (list of arrays, {image stem: (pack number, row)})."""
    global _PACK
    if _PACK is None:
        arrays, index = [], {}
        for prefix in os.environ.get("HOTROAD_IMAGE_PACK", "").split(os.pathsep):
            if prefix and os.path.exists(prefix + ".npy") and os.path.exists(prefix + ".txt"):
                ids = Path(prefix + ".txt").read_text(encoding="utf-8").split()
                arrays.append(np.load(prefix + ".npy", mmap_mode="r"))
                for k, name in enumerate(ids):
                    index.setdefault(name, (len(arrays) - 1, k))
        _PACK = (arrays or None, index)
    return _PACK


def imread_rgb(path, return_alpha: bool = False):
    """Read an image as HxWx3 uint8 RGB (works with non-ASCII paths)."""
    if not return_alpha:
        pack, index = _image_pack()
        if pack is not None:
            hit = index.get(Path(path).stem)
            if hit is not None:
                return np.array(pack[hit[0]][hit[1]])
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"cannot decode image: {path}")
    if img.dtype == np.uint16:
        img = (img >> 8).astype(np.uint8)
    elif img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    alpha = None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        alpha = img[:, :, 3]
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return (img, alpha) if return_alpha else img


def imwrite_rgb(path, img: np.ndarray) -> None:
    ok, buf = cv2.imencode(Path(path).suffix or ".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    if not ok:
        raise IOError(f"cannot encode image: {path}")
    buf.tofile(str(path))


# ----------------------------------------------------------------------------
# submission
# ----------------------------------------------------------------------------
def write_submission(path, ids: Sequence[str], wkts: Sequence[str]) -> None:
    if len(ids) != len(wkts):
        raise ValueError("ids and wkts differ in length")
    with Path(path).open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(SUBMISSION_COLUMNS)
        writer.writerows((i, w, "") for i, w in zip(ids, wkts))


def validate_submission(sub_path, sample_path, size: Tuple[int, int] = (256, 256),
                        sizes: Optional[Dict[str, Tuple[int, int]]] = None,
                        max_vertices: int = 4096) -> dict:
    """Raise ValueError if the file would be rejected or mis-scored; return summary stats.

    size / sizes are (height, width) of the tiles.
    """
    with Path(sub_path).open(encoding="utf-8-sig", newline="") as fh:
        header = next(csv.reader(fh))
    if tuple(header) != SUBMISSION_COLUMNS:
        raise ValueError(f"header must be {SUBMISSION_COLUMNS}, got {tuple(header)}")
    sub = read_rows(sub_path, SUBMISSION_COLUMNS)
    sample = read_rows(sample_path, ("ID",))
    if [r["ID"] for r in sub] != [r["ID"] for r in sample]:
        raise ValueError("IDs or their order differ from the sample submission")
    non_empty = total_vertices = worst = 0
    total_len = 0.0
    for r in sub:
        if r["metres_per_pixel"] not in ("", None):
            raise ValueError(f"{r['ID']}: metres_per_pixel must be blank")
        geom = from_wkt(r["geometry"])
        if geom is None or geom.geom_type != "MultiLineString":
            raise ValueError(f"{r['ID']}: geometry must be a MULTILINESTRING")
        if geom.has_z:
            raise ValueError(f"{r['ID']}: geometry must be two-dimensional")
        if geom.is_empty:
            continue
        h, w = (sizes or {}).get(r["ID"], size)
        x0, y0, x1, y1 = geom.bounds
        if x0 < -1e-6 or y0 < -1e-6 or x1 > w + 1e-6 or y1 > h + 1e-6:
            raise ValueError(f"{r['ID']}: coordinates outside the tile ({geom.bounds})")
        nv = sum(len(g.coords) for g in geom.geoms)
        if nv > max_vertices:
            raise ValueError(f"{r['ID']}: {nv} vertices exceeds the limit of {max_vertices}")
        if any(len(g.coords) < 2 for g in geom.geoms):
            raise ValueError(f"{r['ID']}: a line has fewer than 2 points")
        non_empty += 1
        total_vertices += nv
        worst = max(worst, nv)
        total_len += geom.length
    return {"rows": len(sub), "non_empty": non_empty, "total_vertices": total_vertices,
            "max_vertices_in_tile": worst, "total_length_px": round(total_len, 1)}
