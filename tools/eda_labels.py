"""Label-side EDA on the real data: cities, label statistics, how the organiser-style scorer
reacts to offsets / missing border ends / false roads, and the ceiling of our own
post-processing (reference centrelines -> perfect band -> post-processing -> score).

    python -I tools/eda_labels.py --data-dir /path/to/zindi --out /path/to/eda [--limit 0]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.io import parse_lines, read_rows, to_float  # noqa: E402
from hotroad.metrics import ScoreCfg, aggregate, score_tile  # noqa: E402
from hotroad.par import worker_pool  # noqa: E402
from hotroad.postprocess import PostCfg, prob_to_lines  # noqa: E402
from hotroad.raster import band_targets  # noqa: E402
from hotroad.scorer_raster import draw_mask, drop_small_fragments, mask_to_graph  # noqa: E402

HW = (256, 256)
CFG = ScoreCfg()


def city_of(mpp: float) -> str:
    return "stellenbosch" if mpp < 0.27 else "nairobi" if mpp > 0.297 else "freetown"


def shift(lines, dx, dy):
    return [ln + np.array([dx, dy]) for ln in lines]


def shorten_border_ends(lines, px):
    """Pull every line end that lies on the tile border back by `px` along the line."""
    out = []
    for ln in lines:
        ln = ln.copy()
        for end in (0, -1):
            p = ln[end]
            if min(p) <= 1e-6 or max(p) >= 256 - 1e-6:
                q = ln[1] if end == 0 else ln[-2]
                d = np.hypot(*(q - p))
                if d > px + 1e-6:
                    ln[end] = p + (q - p) * px / d
        out.append(ln)
    return out


def variants(lines, mpp):
    band = band_targets(lines, 256, 256, [1.5 / mpp]) if lines else np.zeros((1, 256, 256), np.float32)
    stub = [np.array([[100.0, 100.0], [140.0, 100.0]])]
    return {
        "identity": lines,
        "shift_0.5m": shift(lines, 0.5 / mpp, 0), "shift_1.0m": shift(lines, 1.0 / mpp, 0),
        "shift_1.5m": shift(lines, 1.5 / mpp, 0), "shift_2.0m": shift(lines, 2.0 / mpp, 0),
        "border_ends_-3m": shorten_border_ends(lines, 3.0 / mpp),
        "border_ends_-5m": shorten_border_ends(lines, 5.0 / mpp),
        "all_empty": [],
        "stub_on_empty_tiles": lines if lines else stub,
        "oracle_post_default": prob_to_lines(band, mpp, PostCfg()),
        "oracle_post_no_bridge_up1": prob_to_lines(band, mpp, PostCfg(bridge_m=0.0, upscale=1)),
    }


def job(args):
    tile, lines, mpp = args
    mask = draw_mask(lines, 256, 256)
    g = mask_to_graph(drop_small_fragments(mask, mpp), mpp)
    stats = {"id": tile, "city": city_of(mpp), "mpp": mpp, "empty": not lines,
             "len_m": float(sum(np.hypot(*np.diff(ln, axis=0).T).sum() for ln in lines) * mpp),
             "px": int(mask.sum()), "nodes": g.n, "edges": len(g.edges),
             "junction_nodes": int(sum(1 for k in range(g.n) if sum((u == k) + (v == k) for u, v, _ in g.edges) >= 3)),
             "kept_len_m": float(g.lengths.sum())}
    scores = {name: score_tile(pred, lines, mpp, HW, CFG) for name, pred in variants(lines, mpp).items()}
    return stats, scores


def fmt(s):
    return (f"score {s['score']:.4f} | F1 {s['f1']:.4f} (P {s['precision']:.3f} R {s['recall']:.3f}) | "
            f"APLS {s['apls']:.4f} over {s['apls_tiles']} tiles | TOPO {s['topo']:.4f} (P {s['topo_p']:.3f} R {s['topo_r']:.3f})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = read_rows(Path(args.data_dir) / "Train.csv", ("ID", "geometry"))
    if args.limit:
        rows = rows[:: max(1, len(rows) // args.limit)]
    jobs = [(r["ID"], parse_lines(r["geometry"]), to_float(r["metres_per_pixel"], 0.2953)) for r in rows]
    with worker_pool(args.workers) as pool:
        done = pool.map(job, jobs, chunksize=16)
    stats = [d[0] for d in done]
    L = [f"# Label EDA ({len(stats)} train tiles, raster scorer)\n"]

    test = read_rows(Path(args.data_dir) / "Test.csv", ("ID",))
    L.append("## Cities (from metres-per-pixel)\n")
    for name, group in (("train", [s["mpp"] for s in stats]), ("test", [to_float(r["metres_per_pixel"], 0.2953) for r in test])):
        cities = [city_of(m) for m in group]
        L.append(f"- {name}: " + ", ".join(f"{c} {cities.count(c)} ({100 * cities.count(c) / len(cities):.1f}%)"
                                             for c in ("freetown", "nairobi", "stellenbosch")))
    L.append("\n## Labels per city\n")
    L.append("| city | tiles | empty | median road m | median nodes | tiles with a junction | tiles < 10 m road | APLS-skipped (non-empty) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for city in ("freetown", "nairobi", "stellenbosch", "all"):
        sel = [k for k, s in enumerate(stats) if city in ("all", s["city"])]
        if not sel:
            continue
        st = [stats[k] for k in sel]
        non = [s for s in st if not s["empty"]]
        skipped = sum(1 for k in sel if not stats[k]["empty"] and done[k][1]["identity"]["apls"] is None)
        L.append(f"| {city} | {len(st)} | {100 * np.mean([s['empty'] for s in st]):.1f}% | "
                 f"{np.median([s['len_m'] for s in non]):.0f} | {np.median([s['nodes'] for s in non]):.0f} | "
                 f"{100 * np.mean([s['junction_nodes'] > 0 for s in non]):.0f}% | "
                 f"{100 * np.mean([s['len_m'] < 10 for s in non]):.1f}% | {skipped} |")

    L.append("\n## What the scorer does to simple edits of the reference\n")
    names = list(done[0][1].keys())
    table = {}
    for name in names:
        table[name] = aggregate([d[1][name] for d in done], CFG)
        L.append(f"- `{name}`: {fmt(table[name])}")
    L.append("\n## Our post-processing ceiling per city (`oracle_post_default`)\n")
    for city in ("freetown", "nairobi", "stellenbosch"):
        part = [d[1]["oracle_post_default"] for d in done if d[0]["city"] == city]
        if part:
            L.append(f"- {city}: {fmt(aggregate(part, CFG))}")

    # where does the oracle lose TOPO / APLS? worst tiles for inspection
    worst = sorted(((d[1]["oracle_post_default"]["t_ref"] - d[1]["oracle_post_default"]["t_hit"], d[0]["id"]) for d in done), reverse=True)[:25]
    L.append("\n## Tiles where the oracle loses most TOPO holes\n\n" + ", ".join(f"{i} ({n})" for n, i in worst))
    low_apls = sorted(((d[1]["oracle_post_default"]["apls"], d[0]["id"]) for d in done
                       if d[1]["oracle_post_default"]["apls"] is not None))[:25]
    L.append("\n## Tiles where the oracle has the lowest APLS\n\n" + ", ".join(f"{i} ({a:.2f})" for a, i in low_apls))

    report = "\n".join(L) + "\n"
    (out / "LABEL_EDA.md").write_text(report, encoding="utf-8")
    (out / "label_stats.json").write_text(json.dumps(stats))
    print(report)


if __name__ == "__main__":
    main()
