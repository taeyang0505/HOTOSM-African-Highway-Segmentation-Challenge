"""Decode every tile once into one memory-mappable array, so training does not decode PNGs again and again.

    python tools/pack_images.py --img-dir data/zindi/images --out data/zindi/images_pack
    export HOTROAD_IMAGE_PACK=data/zindi/images_pack      # hotroad.io.imread_rgb then reads from the pack

Writes <out>.npy (N x 256 x 256 x 3 uint8, RGB, exactly what imread_rgb returns) and <out>.txt (the N image stems).
Mosaic training reads about 8 neighbouring tiles per sample; decoding them was 25 of 37 ms per sample.
"""
from __future__ import annotations

import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

os.environ.pop("HOTROAD_IMAGE_PACK", None)      # read the PNGs themselves, never an older pack (workers inherit this)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.io import imread_rgb  # noqa: E402


def _load(path: str) -> np.ndarray:
    return imread_rgb(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-dir", required=True, nargs="+", help="one or more folders of PNG tiles (stems must be unique)")
    ap.add_argument("--out", required=True, help="path without extension")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    files = sorted(f for d in args.img_dir for f in Path(d).glob("*.png"))
    if not files:
        raise SystemExit(f"no PNG files in {args.img_dir}")
    if len({f.stem for f in files}) != len(files):
        raise SystemExit("two images share a file name: the pack is looked up by name")
    first = imread_rgb(files[0])
    out = np.lib.format.open_memmap(args.out + ".npy", mode="w+", dtype=np.uint8, shape=(len(files),) + first.shape)
    with Pool(args.workers) as pool:
        for k, img in enumerate(pool.imap(_load, [str(f) for f in files], chunksize=64)):
            if img.shape != first.shape:
                raise SystemExit(f"{files[k].name}: shape {img.shape}, expected {first.shape}")
            out[k] = img
    out.flush()
    Path(args.out + ".txt").write_text("\n".join(f.stem for f in files) + "\n", encoding="utf-8")
    print(f"{len(files)} images of shape {first.shape} -> {args.out}.npy ({out.nbytes / 2**30:.2f} GB)")


if __name__ == "__main__":
    main()
