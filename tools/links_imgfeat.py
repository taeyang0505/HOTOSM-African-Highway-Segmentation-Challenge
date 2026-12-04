"""Image features for gap-closing candidates: does the photo along a candidate link look like the road it joins?

Recomputes the candidates of eda/links/value_*.npz tile by tile (same post config, same order) and, from the
3x3 neighbourhood mosaic of the tile's imagery, measures colour/texture along each link against the road pixels on
both of its ends. Saves IMG (n, len(links.IMG_FEATURES)) aligned with the value file's rows.

    python -I tools/links_imgfeat.py --probs runs/oof_r1_ctx/f*.npz --post configs/post_ctx_v5_ens.yaml \
        --value eda/links/value_r1.npz --out eda/links/img_r1.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "eda_metric"))
from hotroad import links  # noqa: E402
from hotroad.dataset import Neighbourhood, load_rows  # noqa: E402
from hotroad.par import worker_pool  # noqa: E402
from hotroad.postprocess import PostCfg, _fill_missing_sides, prob_to_graph  # noqa: E402
from hotroad.testlike import read_layout  # noqa: E402
from tile_anatomy import DATA, load_all  # noqa: E402

_HOOD = None


def _init(split):
    global _HOOD
    rows = load_rows(DATA / "zindi", "Train.csv" if split == "train" else "Test.csv", labels=False)
    _HOOD = Neighbourhood(rows, read_layout(DATA / "eda/layout.csv", split), ring=1, size=256, cache=64)


def job(args):
    tid, prob, mpp, presence, margin, present, cfg = args
    prob = _fill_missing_sides(prob.astype(np.float32) / 255.0, margin, present)
    if presence is not None and np.isfinite(presence) and presence < cfg.gate_presence:
        return tid, None
    out = prob_to_graph(prob, mpp, cfg, presence, stop_at_links=True)
    if out is None:
        return tid, None
    g0, narrow, wide = out
    px = 1.0 / max(float(mpp), 1e-6)
    cands = links.candidates(g0, narrow, wide, float(mpp), cfg.link_gap_m * px, cfg.border_px, cfg.dir_px, presence)
    if not cands:
        return tid, None
    if _HOOD is None:
        _init("train")
    img, valid = None, None
    if _HOOD.has(tid):
        img, _, valid = _HOOD.build(tid)
    feats = links.image_features(g0, cands, img, valid, offset=256 - margin, mpp=float(mpp))
    return tid, feats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--value", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    cfg = PostCfg.from_dict(yaml.safe_load(Path(args.post).read_text()))
    _, probs, mpps, presence, present, margin, keep, _ = load_all(args.probs, None, args.workers)
    v = np.load(args.value, allow_pickle=True)
    vt = v["tile"]
    need = list(dict.fromkeys(vt.tolist()))
    jobs = [(t, probs[t], mpps[t], presence[t], margin, present.get(t) if present else None, cfg) for t in need]
    got = {}
    with worker_pool(args.workers) as pool:
        for n, (tid, f) in enumerate(pool.imap_unordered(job, jobs, chunksize=4)):
            got[tid] = f
            if n % 500 == 0:
                print("tiles", n, flush=True)
    IMG = np.full((len(vt), len(links.IMG_FEATURES)), np.nan, dtype=np.float32)
    bad = 0
    for t in need:
        rows = np.flatnonzero(vt == t)
        f = got.get(t)
        if f is None or len(f) != len(rows):
            bad += 1
            continue
        IMG[rows] = f
    print(f"tiles {len(need)}, count mismatches {bad}, rows with features {np.isfinite(IMG[:, 0]).sum()}/{len(vt)}")
    np.savez_compressed(args.out, IMG=IMG, features=np.array(links.IMG_FEATURES))


if __name__ == "__main__":
    main()
