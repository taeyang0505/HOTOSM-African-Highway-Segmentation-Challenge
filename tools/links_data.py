"""Training rows for the learned gap closing (hotroad/links.py) from out-of-fold context caches.

    python -I tools/links_data.py --probs runs/oof_r1_ctx/f0.npz ... --post configs/post_ctx_v5_ens.yaml --out eda/links/r1.npz

Every validation tile of every cache: the graph at the gap-closing step, its candidate links, their features and
labels (1 = the reference graph joins the two points directly, 0 = not, -1 = an end lies outside the tile).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad import links  # noqa: E402
from hotroad.infer import load_probs  # noqa: E402
from hotroad.io import parse_lines, read_rows  # noqa: E402
from hotroad.par import worker_pool  # noqa: E402
from hotroad.postprocess import PostCfg, _fill_missing_sides, prob_to_graph  # noqa: E402
from hotroad.testlike import read_folds, read_layout  # noqa: E402


def window_refs(tid, labels, pos, where, margin, present):
    """Reference lines of the tile and its labelled, present neighbours in window coordinates, and the known-cell mask."""
    comp, x, y = where[tid]
    lines, known = [], np.zeros((3, 3), dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if present is not None and not present[dy + 1][dx + 1]:
                continue
            nid = tid if dx == 0 and dy == 0 else pos.get((comp, x + dx, y + dy))
            if nid is None or nid not in labels:
                continue
            known[dy + 1, dx + 1] = True
            off = np.array([margin + dx * 256.0, margin + dy * 256.0])
            lines += [np.asarray(ln, dtype=np.float64) + off for ln in labels[nid]]
    return lines, known


def job(args):
    tid, prob, mpp, presence, margin, present, cfg, ref, known = args
    prob = prob.astype(np.float32) / 255.0
    if margin > 0:
        prob = _fill_missing_sides(prob, margin, present)
    if presence is not None and np.isfinite(presence) and presence < cfg.gate_presence:
        return tid, None
    out = prob_to_graph(prob, mpp, cfg, presence, stop_at_links=True)
    if out is None:
        return tid, None
    graph, narrow, wide = out
    px = 1.0 / max(float(mpp), 1e-6)
    cands = links.candidates(graph, narrow, wide, float(mpp), cfg.link_gap_m * px, cfg.border_px, cfg.dir_px, presence)
    if not cands:
        return tid, None
    def known_fn(pts):
        q = np.floor((np.asarray(pts) - margin) / 256.0).astype(int) + 1
        ok = (q >= 0).all(1) & (q <= 2).all(1)
        out = np.zeros(len(q), dtype=bool)
        out[ok] = known[q[ok, 1], q[ok, 0]]
        return out
    y = links.label_links(cands, graph, ref, known_fn)
    return tid, (np.stack([c["f"] for c in cands]), y)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--data-dir", default=str(Path.home() / "대회_data/HOTOSM"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    D = Path(args.data_dir)
    cfg = PostCfg.from_dict(yaml.safe_load(Path(args.post).read_text()))
    labels = {r["ID"]: parse_lines(r.get("geometry")) for r in read_rows(D / "zindi/Train.csv", ("ID",))}
    fold, _ = read_folds(D / "zindi/folds_spatial.csv")
    where = read_layout(D / "eda/layout.csv")
    pos = {v: k for k, v in where.items()}
    X, Y, F, T = [], [], [], []
    for path in args.probs:
        c = load_probs(path)
        margin = int(c["margin"])
        jobs = []
        for k, t in enumerate(c["ids"]):
            present = None if c["present"] is None else c["present"][k]
            ref, known = window_refs(t, labels, pos, where, margin, present)
            jobs.append((t, c["probs"][k], float(c["mpp"][k]), float(c["presence"][k]), margin, present, cfg, ref, known))
        with worker_pool(args.workers) as pool:
            for tid, res in pool.imap_unordered(job, jobs, chunksize=8):
                if res is None:
                    continue
                X.append(res[0]); Y.append(res[1])
                F.append(np.full(len(res[1]), fold.get(tid, -1))); T.append(np.full(len(res[1]), tid))
        print(path, "rows so far", sum(len(y) for y in Y), flush=True)
    X, Y, F, T = np.concatenate(X), np.concatenate(Y), np.concatenate(F), np.concatenate(T)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, X=X, y=Y, fold=F, tile=T, features=np.array(links.FEATURES))
    known = Y >= 0
    print(f"saved {args.out}: {len(Y)} candidates, {known.sum()} labelled, positive rate {Y[known].mean():.3f}")


if __name__ == "__main__":
    main()
