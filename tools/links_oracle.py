"""Which gap-closing links raise the SCORE (not: which ones the reference draws)?

For every tile of the out-of-fold caches: the graph at the gap-closing step, every candidate link added on its own,
the tile scored with and without it. A link's value = linearised change of the pooled leaderboard score (gradient
of the pooled score at the r1 5-fold baseline, eda/metric/cand_r1x5.npz). Also the oracle: per dead end the best link
if its value is positive, all chosen links added together, scored. Saves per-candidate features and values.

    python -I tools/links_oracle.py --probs runs/oof_r1_ctx/f*.npz --post configs/post_ctx_v5_ens.yaml --out eda/links/value.npz
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "eda_metric"))
from hotroad import links  # noqa: E402
from hotroad.metrics import ScoreCfg, aggregate, score_tile  # noqa: E402
from hotroad.par import worker_pool  # noqa: E402
from hotroad.postprocess import (PostCfg, _fill_missing_sides, _polyline_length, city_of, clip_lines,  # noqa: E402
                                 prob_to_graph, prob_to_lines, shift_lines)
from tile_anatomy import DATA, load_all  # noqa: E402

KEYS = ("hit_p", "n_p", "hit_r", "n_r", "apls", "t_hit", "t_pred", "t_ref")


def finish(graph, mpp, cfg, margin):
    """The rest of prob_to_graph + prob_to_lines after gap closing (context mode, no twigs)."""
    px = 1.0 / max(float(mpp), 1e-6)
    if cfg.junction_near_m > 0:
        graph.straighten_junctions(cfg.junction_near_m * px, cfg.junction_far_m * px, cfg.junction_move_m * px)
    graph.extend_to_border(cfg.border_px, cfg.dir_px)
    lines = graph.export(cfg.smooth_px * max(1, int(cfg.upscale)), cfg.simplify_px, cfg.ndigits, cfg.max_vertices)
    width, height = graph.W - 2 * margin, graph.H - 2 * margin
    lines = clip_lines(lines, margin, margin, margin + width, margin + height, cfg.ndigits,
                       min_len=max(cfg.min_len_border_m / max(float(mpp), 1e-6), cfg.clip_min_px))
    if not lines or (cfg.tile_min_len_m > 0 and sum(_polyline_length(ln) for ln in lines) * mpp < cfg.tile_min_len_m):
        return []
    shift = cfg.city_shift_m.get(city_of(mpp)) if cfg.city_shift_m else None
    if shift is not None and (shift[0] or shift[1]):
        lines = shift_lines(lines, np.asarray(shift, dtype=np.float64) / mpp, width, height, cfg.ndigits)
    return lines


def stats(lines, ref, mpp, scfg):
    t = score_tile(lines, ref, mpp, (256, 256), scfg)
    return np.array([np.nan if t[k] is None else t[k] for k in KEYS], dtype=np.float64)


def value(delta_stats, grad, w):
    a = np.nan_to_num(delta_stats)
    return w * (grad[:8] @ np.r_[a[:4], 0.0, a[5:8]] + grad[8] * a[4] + grad[9] * delta_stats[8])


def job(args):
    tid, prob, mpp, presence, margin, present, cfg, ref, w, grad = args
    scfg = ScoreCfg(profile="lb")
    raw = prob
    prob = prob.astype(np.float32) / 255.0
    prob = _fill_missing_sides(prob, margin, present)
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

    def with_links(chosen):
        g = copy.deepcopy(g0)
        if chosen:
            links.apply(g, [cands[i] for i in chosen], np.ones(len(chosen)), 0.5)
            g.prune_spurs(cfg.spur_m * px, cfg.border_px)
        return finish(g, mpp, cfg, margin)

    def full(lines):
        s = stats(lines, ref, mpp, scfg)
        return np.r_[s, float(not np.isnan(s[4]))]

    s_none = full(with_links([]))
    vals = np.zeros(len(cands))
    for i in range(len(cands)):
        vals[i] = value(full(with_links([i])) - s_none, grad, w)
    best = {}
    for i, c in enumerate(cands):
        if vals[i] > 0 and (c["leaf"] not in best or vals[i] > vals[best[c["leaf"]]]):
            best[c["leaf"]] = i
    s_oracle = full(with_links(sorted(best.values())))
    s_rule = full(prob_to_lines(raw, mpp, cfg, presence, margin, present))
    return tid, (np.stack([c["f"] for c in cands]), vals, s_none, s_oracle, s_rule)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    cfg = PostCfg.from_dict(yaml.safe_load(Path(args.post).read_text()))
    labels, probs, mpps, presence, present, margin, keep, weights = load_all(args.probs, None, args.workers)
    # gradient of the pooled score w.r.t. weighted totals at the r1 5-fold baseline
    d = np.load(DATA / "eda/metric/cand_r1x5.npz", allow_pickle=True)
    k0 = int(np.argmin(np.abs(d["values"][:, 0] - 0.3965) + np.abs(d["values"][:, 1] - 47.0628)))
    S, w = d["stats"][k0], d["w"]
    tot = np.array([(w * S[:, j]).sum() for j in (0, 1, 2, 3, 5, 6, 7)])
    ok = ~np.isnan(S[:, 4]); asum, wsum = (w[ok] * S[ok, 4]).sum(), w[ok].sum()

    def sc(t, a, n):
        p, r = t[0] / t[1], t[2] / t[3]; f1 = 2 * p * r / (p + r)
        tp, tr = t[4] / t[5], t[4] / t[6]; topo = 2 * tp * tr / (tp + tr)
        return .5 * f1 + .3 * a / n + .2 * topo
    s0, gt = sc(tot, asum, wsum), np.zeros(7)
    for j in range(7):
        e = np.zeros(7); e[j] = tot[j] * 1e-4; gt[j] = (sc(tot + e, asum, wsum) - s0) / e[j]
    ga = (sc(tot, asum * (1 + 1e-4), wsum) - s0) / (asum * 1e-4)
    gn = (sc(tot, asum, wsum * (1 + 1e-4)) - s0) / (wsum * 1e-4)
    grad = np.r_[gt[:4], 0.0, gt[4:], ga, gn]          # matches value(): 8 stats slots (apls slot 0), then apls, scored
    jobs = [(t, probs[t], mpps[t], presence[t], margin, present.get(t) if present else None, cfg, labels[t], weights[t], grad)
            for t in keep]
    X, V, ids, none_rows, oracle_rows, rule_rows = [], [], [], {}, {}, {}
    with worker_pool(args.workers) as pool:
        for n, (tid, res) in enumerate(pool.imap_unordered(job, jobs, chunksize=4)):
            if res is not None:
                X.append(res[0]); V.append(res[1]); ids.append(np.full(len(res[1]), tid))
                none_rows[tid], oracle_rows[tid], rule_rows[tid] = res[2], res[3], res[4]
            if n % 500 == 0:
                print("tiles", n, flush=True)
    np.savez_compressed(args.out, X=np.concatenate(X), v=np.concatenate(V), tile=np.concatenate(ids),
                        features=np.array(links.FEATURES))
    # pooled scores: tiles without candidates are the same in both settings, so compare on the tiles that had any
    def pooled(rows):
        tl = [dict(zip(KEYS, [None if (k == "apls" and np.isnan(r[4])) else float(r[i]) for i, k in enumerate(KEYS)]))
              for r in rows]
        return tl
    have = sorted(none_rows)
    wts = [weights[t] for t in have]
    a_none = aggregate(pooled([none_rows[t] for t in have]), ScoreCfg(profile="lb"), wts)
    a_orc = aggregate(pooled([oracle_rows[t] for t in have]), ScoreCfg(profile="lb"), wts)
    a_rule = aggregate(pooled([rule_rows[t] for t in have]), ScoreCfg(profile="lb"), wts)
    print(f"tiles with candidates only: rule bridges {a_rule['score']:.4f} (TOPO {a_rule['topo']:.4f}, APLS {a_rule['apls']:.4f})")
    v = np.concatenate(V)
    print(f"{len(have)} tiles with candidates, {len(v)} candidates, value > 0: {(v > 0).mean():.3f}")
    print(f"tiles with candidates only: no links {a_none['score']:.4f}  oracle links {a_orc['score']:.4f}  "
          f"(TOPO {a_none['topo']:.4f} -> {a_orc['topo']:.4f}, APLS {a_none['apls']:.4f} -> {a_orc['apls']:.4f})")


if __name__ == "__main__":
    main()
