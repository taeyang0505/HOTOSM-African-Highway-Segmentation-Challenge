"""Where does APLS go? It is a per-tile mean, so whole-tile zeros hurt most. Split the tiles and price each group."""
import pickle, sys, json
from pathlib import Path
import numpy as np
ROOT = Path("/Users/hongtaeyang/Desktop/대회/HOTOSM")
sys.path.insert(0, str(ROOT))
from hotroad.metrics import ScoreCfg, aggregate, score_dataset
def main():
    data = pickle.loads(Path(sys.argv[1]).read_bytes())
    pred, refs, w, mpps = data["pred"], data["refs"], data["w"], data["mpps"]
    keep = list(pred)
    cfg = ScoreCfg(profile="lb")
    _, tiles = score_dataset(pred, refs, mpps, cfg=cfg, workers=6, return_tiles=True)
    pickle.dump(tiles, open(Path(sys.argv[1]).with_name("tiles_r1_v4.pkl"), "wb"))
    base = aggregate([tiles[t] for t in keep], cfg, [w[t] for t in keep])
    print(f"current {base['score']:.4f}  F1 {base['f1']:.4f}  APLS {base['apls']:.4f} over {base['apls_tiles']} tiles  TOPO {base['topo']:.4f}")
    def length(lines, mpp):
        return float(sum(np.hypot(*np.diff(np.asarray(ln, float), axis=0).T).sum() for ln in lines)) * mpp
    groups = {}
    for t in keep:
        a = tiles[t]["apls"]
        r, p = length(refs[t], mpps[t]), length(pred[t], mpps[t])
        if a is None:
            g = "not scored (both empty, or label too short)"
        elif r == 0:
            g = "label empty, we drew something -> 0"
        elif p == 0:
            g = "label has roads, we drew nothing -> 0"
        elif a == 0:
            g = "both have roads, APLS exactly 0"
        elif a < 0.5:
            g = "both have roads, APLS 0..0.5"
        elif a < 0.9:
            g = "both have roads, APLS 0.5..0.9"
        else:
            g = "both have roads, APLS >= 0.9"
        groups.setdefault(g, []).append((w[t], 0.0 if a is None else a, r, p, t))
    scored = sum(x[0] for g, v in groups.items() if not g.startswith("not scored") for x in v)
    total_w = sum(w[t] for t in keep)
    print(f"{'group':48s} {'tiles':>7s} {'of scored':>10s} {'mean APLS':>10s} {'APLS lost':>10s}   median label m / drawn m")
    for g, v in sorted(groups.items(), key=lambda kv: -sum(x[0] for x in kv[1])):
        ww = np.array([x[0] for x in v]); aa = np.array([x[1] for x in v])
        share = ww.sum() / scored
        lost = (ww * (1 - aa)).sum() / scored if not g.startswith("not scored") else 0.0
        print(f"{g:48s} {ww.sum():7.0f} {100 * share if not g.startswith('not') else 0:9.1f}% {np.average(aa, weights=ww):10.3f} {lost:10.4f}   "
              f"{np.median([x[2] for x in v]):6.1f} / {np.median([x[3] for x in v]):6.1f}")
    # price: what if a whole-tile zero were avoided
    def rescored(fix):
        out = []
        for t in keep:
            d = dict(tiles[t]); fix(t, d); out.append(d)
        s = aggregate(out, cfg, [w[t] for t in keep]); return s
    both = [x[1] for g, v in groups.items() if g.startswith("both") for x in v]
    bw = [x[0] for g, v in groups.items() if g.startswith("both") for x in v]
    avg_both = float(np.average(both, weights=bw))
    def fix_a(t, d):
        if d["apls"] == 0 and length(refs[t], mpps[t]) == 0: d["apls"] = None
    def fix_b(t, d):
        if d["apls"] == 0 and length(refs[t], mpps[t]) > 0 and length(pred[t], mpps[t]) == 0: d["apls"] = avg_both
    for name, f in (("empty-label tiles left empty (APLS only)", fix_a), ("no missed tile: they score like the others (APLS only)", fix_b)):
        s = rescored(f); print(f"if {name}: APLS {s['apls']:.4f} -> total {s['score']:.4f} ({s['score'] - base['score']:+.4f})")
    # label length of the zero-by-miss tiles
    for g in ("label has roads, we drew nothing -> 0", "label empty, we drew something -> 0"):
        v = groups.get(g, [])
        if v:
            r = np.array([x[2] for x in v]); p = np.array([x[3] for x in v])
            print(f"{g}: label length quartiles {np.percentile(r, [25, 50, 75]).round(1)} m; drawn length quartiles {np.percentile(p, [25, 50, 75]).round(1)} m")

if __name__ == '__main__':
    main()
