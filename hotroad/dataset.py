"""Row loading and the torch Dataset that turns (image, centrelines) into training tensors."""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .augment import apply_affine, cutout, occlude_roads, photometric, random_affine, warp_image
from .io import imread_rgb, parse_lines, read_rows, to_float
from .raster import band_targets, half_width_px, half_widths_px, junction_target, orientation_target

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DEFAULT_AUG = {
    "rotate_any_prob": 0.5,     # otherwise a random multiple of 90 degrees (no blank corners)
    "scale": (0.8, 1.25),
    "flip": True,
    "photo_prob": 0.9,
    "photo_strength": 1.0,
    "photo_degrade": 1.0,       # how often detail is destroyed (blur, resampling, noise, JPEG); 0 = colour changes only
    "cutout_prob": 0.25,
    "occlude_prob": 0.0,        # share of samples with stretches of labelled road covered (hotroad.augment.occlude_roads)
    "occlude_n": 3,             # at most this many covers per sample
    "mosaic_prob": 0.0,         # share of samples cut from the tile's neighbourhood mosaic (needs a layout)
    "mosaic_ring": 1,           # tiles of surroundings on each side of the mosaic (2 for 512-px windows)
}


def load_rows(data_dir, csv_name: str, img_dir: str = "images", origin: str = "corner",
              default_mpp: float = 0.28, labels: bool = True, source: str = "") -> List[dict]:
    """Read a competition-style CSV into a list of row dicts.

    Each row: id, image (path), mpp, source, and - when labels=True - lines.
    """
    data_dir = Path(data_dir)
    rows = read_rows(data_dir / csv_name, ("ID",))
    out = []
    for r in rows:
        item = {"id": r["ID"], "image": str(data_dir / img_dir / f"{r['ID']}.png"),
                "mpp": to_float(r.get("metres_per_pixel"), default_mpp), "source": source,
                "weight": to_float(r.get("weight"), 1.0)}            # optional column: sampling weight of an extra tile
        if labels:
            item["lines"] = parse_lines(r.get("geometry"), origin)
        out.append(item)
    return out


def normalise(img: np.ndarray) -> np.ndarray:
    """HxWx3 uint8 RGB -> 3xHxW float32, ImageNet statistics."""
    return np.ascontiguousarray(((img.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1))


class Neighbourhood:
    """A tile together with the tiles around it, as one image with one set of centrelines.

    `layout` maps tile ID -> (component, x, y) (tools/eda_layout.py). Only tiles present in `rows`
    are ever shown, so passing the training split keeps validation tiles out of the mosaics.
    Cutting training windows from this mosaic gives every position of the city grid as a sample,
    with real imagery instead of blank corners after rotation or zooming out.
    """

    def __init__(self, rows: Sequence[dict], layout: Dict[str, Tuple[int, int, int]], ring: int = 1,
                 size: int = 256, cache: int = 1500):
        self.rows = {r["id"]: r for r in rows}
        self.pos = {t: tuple(layout[t]) for t in self.rows if t in layout}
        self.at = {p: t for t, p in self.pos.items()}
        self.ring, self.size, self.cache_size = int(ring), int(size), int(cache)
        self._cache: "OrderedDict[str, np.ndarray]" = OrderedDict()

    def has(self, tile: str) -> bool:
        return tile in self.pos

    @property
    def centre_box(self) -> Tuple[float, float, float, float]:
        a = float(self.ring * self.size)
        return a, a, a + self.size, a + self.size

    def _image(self, tile: str) -> np.ndarray:
        img = self._cache.get(tile)
        if img is None:
            img = imread_rgb(self.rows[tile]["image"])
            self._cache[tile] = img
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(tile)
        return img

    def lines_of(self, tile: str, key: str) -> List[np.ndarray]:
        """Lines stored under `key` of the tile and its neighbours, in mosaic pixels (same placement as build)."""
        comp, x0, y0 = self.pos[tile]
        n, size, out = 2 * self.ring + 1, self.size, []
        for j in range(n):
            for i in range(n):
                other = self.at.get((comp, x0 + i - self.ring, y0 + j - self.ring))
                if other is None:
                    continue
                shift = np.array([i * size, j * size], dtype=np.float64)
                out.extend(np.asarray(ln, dtype=np.float64) + shift for ln in self.rows[other].get(key) or [])
        return out

    def build(self, tile: str):
        """Returns (image (S, S, 3) uint8, lines in mosaic pixels, valid (S, S) uint8), S = (2*ring+1)*size."""
        comp, x0, y0 = self.pos[tile]
        n, size = 2 * self.ring + 1, self.size
        canvas = np.zeros((n * size, n * size, 3), dtype=np.uint8)
        valid = np.zeros((n * size, n * size), dtype=np.uint8)
        lines: List[np.ndarray] = []
        for j in range(n):
            for i in range(n):
                other = self.at.get((comp, x0 + i - self.ring, y0 + j - self.ring))
                if other is None:
                    continue
                img = self._image(other)
                if img.shape[:2] != (size, size):
                    continue
                canvas[j * size:(j + 1) * size, i * size:(i + 1) * size] = img
                valid[j * size:(j + 1) * size, i * size:(i + 1) * size] = 1
                shift = np.array([i * size, j * size], dtype=np.float64)
                lines.extend(np.asarray(ln, dtype=np.float64) + shift for ln in self.rows[other].get("lines") or [])
        return canvas, lines, valid


class MixSampler(torch.utils.data.Sampler):
    """One epoch = every main row once + extra rows drawn by weight, so that the extras are `frac` of the epoch.

    Rows 0..n_main-1 of the dataset are the competition tiles, the rest the extra (external) tiles. The competition
    tiles are never thinned out; extra data makes the epoch longer instead."""

    def __init__(self, n_main: int, weights: Sequence[float], frac: float, generator: Optional[torch.Generator] = None):
        if not 0.0 < frac < 1.0:
            raise ValueError("frac must be between 0 and 1")
        self.n_main = int(n_main)
        self.weights = torch.as_tensor(list(weights), dtype=torch.double).clamp_min(0.0)
        self.k = int(round(self.n_main * frac / (1.0 - frac)))
        self.generator = generator

    def __len__(self) -> int:
        return self.n_main + self.k

    def __iter__(self):
        usable = int((self.weights > 0).sum())
        extra = torch.multinomial(self.weights, self.k, replacement=self.k > usable, generator=self.generator)
        order = torch.cat([torch.arange(self.n_main), self.n_main + extra])
        return iter(order[torch.randperm(len(order), generator=self.generator)].tolist())


def target_channels(lines, h: int, w: int, specs: Sequence[dict], mpp: float, ss: int = 4) -> np.ndarray:
    """(C, h, w) targets, one channel per spec: road bands ({"w_m": ...}) first, then junction discs
    ({"kind": "junction", "r_m": ...}, hotroad.raster.junction_target)."""
    kinds = [spec.get("kind", "band") for spec in specs]
    n_band = kinds.count("band")
    if kinds[:n_band] != ["band"] * n_band or any(k != "junction" for k in kinds[n_band:]):
        raise ValueError("targets: band channels first, then junction channels")
    y = band_targets(lines, h, w, half_widths_px(specs[:n_band], mpp), ss=ss)
    if n_band < len(specs):
        extra = [junction_target(lines, h, w, float(spec.get("r_m", 2.5)) / max(mpp, 1e-6), ss=ss) for spec in specs[n_band:]]
        y = np.concatenate([y, np.stack(extra)], axis=0)
    return y


class RoadDataset(Dataset):
    def __init__(self, rows: Sequence[dict], targets: Sequence[dict], size: int = 256,
                 train: bool = False, aug: Optional[dict] = None, raster_ss: int = 4,
                 mosaic: Optional[Neighbourhood] = None, aux: Optional[dict] = None):
        self.rows = list(rows)
        self.targets = list(targets)
        self.size = int(size)
        self.train = train
        self.aug = {**DEFAULT_AUG, **(aug or {})}
        self.raster_ss = raster_ss
        self.mosaic = mosaic
        # optional auxiliary targets (training only):
        #   orient_bins > 0: orientation class map around the roads (`orient_w_m` wide), see raster.orientation_target
        #   tol_m > 0: a zone `tol_m` beyond the narrow band (target channel `tol_channel`) where predicted road is not
        #              punished - the OSM lines sit ~1.2 m beside the road, road by road (RoadLoss uses batch["tol"])
        self.aux = dict(aux or {})

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> Dict[str, object]:
        row = self.rows[i]
        img = imread_rgb(row["image"])
        h, w = img.shape[:2]
        lines = row.get("lines") or []
        ign = row.get("ign_lines") or []
        mpp = float(row["mpp"])
        if self.train:
            # torch seeds every DataLoader worker from the loader's generator, so this
            # is reproducible for a fixed seed and worker count
            rng = np.random.default_rng(int(torch.randint(0, 2 ** 31 - 1, (1,)).item()))
            a = self.aug
            rotate = "any" if rng.random() < a["rotate_any_prob"] else "d4"
            src_valid, box = None, None
            if (self.mosaic is not None and a["mosaic_prob"] > 0 and self.mosaic.has(row["id"])
                    and rng.random() < a["mosaic_prob"]):
                img, lines, src_valid = self.mosaic.build(row["id"])
                if ign or self.aux.get("ignore_csv"):
                    ign = self.mosaic.lines_of(row["id"], "ign_lines")
                h, w = img.shape[:2]
                box = self.mosaic.centre_box
            mat, zoom = random_affine(rng, (h, w), (self.size, self.size), rotate, tuple(a["scale"]), a["flip"], box)
            img, valid = warp_image(img, mat, (self.size, self.size), src_valid)
            lines = apply_affine(lines, mat)
            ign = apply_affine(ign, mat) if ign else []
            mpp = mpp / zoom
            if a["occlude_prob"] > 0 and lines and rng.random() < a["occlude_prob"]:
                img = occlude_roads(rng, img, lines, int(a["occlude_n"]), valid=valid)
            if rng.random() < a["photo_prob"]:
                img = photometric(rng, img, a["photo_strength"], a["photo_degrade"])
            if rng.random() < a["cutout_prob"]:
                img = cutout(rng, img)
            h = w = self.size
        else:
            valid = np.ones((h, w), dtype=np.uint8)
        y = target_channels(lines, h, w, self.targets, mpp, self.raster_ss)
        y *= valid[None]
        extra: Dict[str, object] = {}
        bins = int(self.aux.get("orient_bins", 0))
        if bins > 0:
            hw = half_width_px({"w_m": float(self.aux.get("orient_w_m", 6.0))}, mpp)
            o = orientation_target(lines, h, w, hw, bins)
            o[valid == 0] = -1
            extra["orient"] = torch.from_numpy(o)
        tol_m = float(self.aux.get("tol_m", 0.0))
        if tol_m > 0:
            k = int(self.aux.get("tol_channel", 1))
            spec = dict(self.targets[k])
            spec["w_m"] = float(spec.get("w_m", 2.0)) + 2.0 * tol_m
            zone = band_targets(lines, h, w, [half_width_px(spec, mpp)], ss=self.raster_ss)[0] * valid
            extra["tol"] = torch.from_numpy(zone[None].astype(np.float32))
        ign_w = float(self.aux.get("ignore_w_m", 0.0))
        if self.train and ign_w > 0:
            if ign:
                z = band_targets(ign, h, w, [half_width_px({"w_m": ign_w}, mpp)], ss=self.raster_ss)[0] * valid
            else:
                z = np.zeros((h, w), dtype=np.float32)
            extra["ign"] = torch.from_numpy(z[None].astype(np.float32))
        return {**extra, "x": torch.from_numpy(normalise(img)),
                "y": torch.from_numpy(y),
                "valid": torch.from_numpy(valid[None].astype(np.float32)),
                "has_road": torch.tensor(float(y[0].max() > 0.5)),
                "mpp": torch.tensor(mpp, dtype=torch.float32),
                "id": row["id"], "index": i}
