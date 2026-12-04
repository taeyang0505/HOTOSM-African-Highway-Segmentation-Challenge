"""First look at the real competition data: everything the pipeline has to assume, measured.

    python tools/preflight_data.py --data-dir /path/to/zindi [--out docs/DATA_REPORT.md]

Checks: file layout, image size / channels / blank areas, metres-per-pixel distribution
(zoom-19 web-mercator tiles have mpp = 0.298582 * cos(latitude), so mpp reveals the
latitude band, i.e. the city), label statistics, the coordinate convention, and how
train and test differ.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.io import imread_rgb, parse_lines, read_rows, to_float  # noqa: E402

Z19_EQUATOR = 156543.03392804097 / 2 ** 19      # metres per pixel at the equator, zoom 19


def quantiles(values, qs=(0, 5, 25, 50, 75, 95, 100)):
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return "n/a"
    return " / ".join(f"{np.percentile(values, q):.4g}" for q in qs)


def latitude(mpp):
    return np.degrees(np.arccos(np.clip(np.asarray(mpp) / Z19_EQUATOR, -1, 1)))


def image_stats(data_dir, ids, limit, rng):
    pick = list(ids) if len(ids) <= limit else list(rng.choice(ids, limit, replace=False))
    sizes, alpha, blank, means, missing = Counter(), 0, [], [], 0
    for tile in pick:
        path = data_dir / "images" / f"{tile}.png"
        if not path.is_file():
            missing += 1
            continue
        img, a = imread_rgb(path, return_alpha=True)
        sizes[img.shape[:2]] += 1
        alpha += a is not None
        blank.append(float((img.max(axis=2) == 0).mean()))
        means.append(img.reshape(-1, 3).mean(0))
    return {"checked": len(pick), "missing": missing, "sizes": dict(sizes), "with_alpha": alpha,
            "blank_frac_mean": float(np.mean(blank)) if blank else 0.0,
            "tiles_with_blank": int(np.sum(np.array(blank) > 0.01)) if blank else 0,
            "rgb_mean": np.mean(means, 0).round(1).tolist() if means else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--sample", type=int, default=600, help="images to open per split")
    ap.add_argument("--out")
    args = ap.parse_args()
    d = Path(args.data_dir)
    rng = np.random.default_rng(0)
    L = []

    L.append(f"# Data report: {d}\n")
    L.append("## Files\n")
    for p in sorted(d.iterdir()):
        L.append(f"- {p.name}" + ("/" if p.is_dir() else f" ({p.stat().st_size / 1e6:.1f} MB)"))
    n_png = sum(1 for _ in (d / "images").glob("*.png")) if (d / "images").is_dir() else 0
    L.append(f"- images/*.png: {n_png}\n")

    train = read_rows(d / "Train.csv", ("ID",))
    test = read_rows(d / "Test.csv", ("ID",)) if (d / "Test.csv").is_file() else []
    L.append(f"## Rows\n\n- Train.csv: {len(train)} rows, columns {list(train[0].keys())}")
    if test:
        L.append(f"- Test.csv: {len(test)} rows, columns {list(test[0].keys())}")
    for name in ("Val.csv", "id_map.csv", "VariableDefinitions.csv"):
        if (d / name).is_file():
            L.append(f"- {name}: present")
    tr_num = sorted(int(r["ID"].split("_")[-1]) for r in train if r["ID"].split("_")[-1].isdigit())
    te_num = sorted(int(r["ID"].split("_")[-1]) for r in test if r["ID"].split("_")[-1].isdigit())
    if tr_num and te_num:
        L.append(f"- ID numbers: train {tr_num[0]}..{tr_num[-1]}, test {te_num[0]}..{te_num[-1]} "
                 f"(interleaved: {tr_num[0] < te_num[-1] and te_num[0] < tr_num[-1]})")

    L.append("\n## Metres per pixel\n")
    for name, rows in (("train", train), ("test", test)):
        mpp = np.array([to_float(r.get("metres_per_pixel")) for r in rows])
        mpp = mpp[np.isfinite(mpp)]
        if len(mpp) == 0:
            L.append(f"- {name}: no values")
            continue
        lat = latitude(mpp)
        bands = Counter(np.round(lat).astype(int).tolist())
        L.append(f"- {name}: n={len(mpp)}, quantiles (0/5/25/50/75/95/100) {quantiles(mpp)}")
        L.append(f"  - implied |latitude| bands (deg: tiles): {dict(sorted(bands.items()))}")
        L.append(f"  - 1 m tolerance = {1 / np.median(mpp):.2f} px at the median; tile width = {256 * np.median(mpp):.1f} m")

    L.append("\n## Images\n")
    for name, rows in (("train", train), ("test", test)):
        if rows:
            L.append(f"- {name}: {image_stats(d, [r['ID'] for r in rows], args.sample, rng)}")

    L.append("\n## Labels (Train.csv)\n")
    lengths, parts, verts, coords_min, coords_max, on_border, ends, decimals = [], [], [], [], [], 0, 0, Counter()
    empty = 0
    for r in train:
        lines = parse_lines(r.get("geometry"))
        mpp = to_float(r.get("metres_per_pixel"), 0.28)
        if not lines:
            empty += 1
            lengths.append(0.0)
            continue
        allp = np.vstack(lines)
        coords_min.append(allp.min(0))
        coords_max.append(allp.max(0))
        lengths.append(sum(float(np.hypot(*np.diff(ln, axis=0).T).sum()) for ln in lines) * mpp)
        parts.append(len(lines))
        verts.append(len(allp))
        for ln in lines:
            for p in (ln[0], ln[-1]):
                ends += 1
                on_border += bool(min(p[0], p[1]) <= 1e-6 or max(p[0], p[1]) >= 256 - 1e-6)
        text = r.get("geometry", "")
        for tok in text.replace("(", " ").replace(")", " ").replace(",", " ").split()[1:40]:
            if tok.replace(".", "", 1).replace("-", "", 1).isdigit():
                decimals[len(tok.split(".")[1]) if "." in tok else 0] += 1
    lengths = np.array(lengths)
    L.append(f"- empty tiles: {empty} / {len(train)} ({100 * empty / len(train):.1f}%)")
    L.append(f"- road length per non-empty tile, metres (0/5/25/50/75/95/100): {quantiles(lengths[lengths > 0])}")
    L.append(f"- tiles with < 5 m of road: {int(((lengths > 0) & (lengths < 5)).sum())}; < 10 m: {int(((lengths > 0) & (lengths < 10)).sum())}")
    L.append(f"- line parts per tile: {quantiles(parts)}; vertices per tile: {quantiles(verts)}")
    if coords_min:
        L.append(f"- coordinate range: min {np.min(coords_min, 0).round(3).tolist()}, max {np.max(coords_max, 0).round(3).tolist()} "
                 "(max == 256 means (0,0) is the tile corner; max == 255 would mean pixel-centre coordinates)")
    L.append(f"- line ends lying on the tile border: {on_border} / {ends} ({100 * on_border / max(ends, 1):.1f}%)")
    L.append(f"- decimals in coordinates (digits: count): {dict(sorted(decimals.items()))}")

    report = "\n".join(L) + "\n"
    print(report)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
