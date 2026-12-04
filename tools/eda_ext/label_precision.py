"""How precisely do the external OSM lines sit on the roads, compared with the competition's own labels?

For label pixels that have a predicted road within 12 px: share within 2 px and within 4 px of it (4 px = the scoring
tolerance). Competition tiles: out-of-fold context predictions. External areas: the QA predictions (probs_qa.npz) and
the labels chosen by the coarse alignment (ALIGN.json)."""
import json, sys
from dataclasses import replace
from pathlib import Path
import numpy as np
import yaml
from scipy.spatial import cKDTree
ROOT = Path("/Users/hongtaeyang/Desktop/대회/HOTOSM")
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from align_roads import densify
from hotroad.infer import load_probs
from hotroad.io import parse_lines, read_rows
from hotroad.postprocess import PostCfg, probs_to_lines
E = Path.home() / "대회_data" / "HOTOSM" / "external"


def shares(lines, labels):
    n = np.zeros(4)
    for t in lines:
        if not lines[t] or not labels.get(t):
            continue
        q = np.vstack([densify(ln, 1.0)[0] for ln in lines[t]])
        p = np.vstack([densify(ln, 1.0)[0] for ln in labels[t]])
        if not len(q) or not len(p):
            continue
        d, _ = cKDTree(q).query(p, k=1)
        n += [len(p), (d <= 12).sum(), (d <= 4).sum(), (d <= 2).sum()]
    return n


def main():
    post = replace(PostCfg.from_dict(yaml.safe_load(open(ROOT / "configs" / "post_v2.yaml"))), city_shift_m={}, min_len_m=8.0,
                   gate_presence=0.0, tile_min_len_m=0.0)
    print(f"{'area':16s} {'tiles':>6s} {'label has a predicted road within 12 px':>40s} {'of those: within 4 px':>22s} {'within 2 px':>12s}")
    groups = {}
    for area in sorted(p for p in E.iterdir() if p.is_dir() and (p / "ALIGN.json").is_file() and (p / "probs_qa.npz").is_file()):
        c = load_probs(area / "probs_qa.npz")
        if len(c["ids"]) < 150:
            continue
        probs = {t: c["probs"][i] for i, t in enumerate(c["ids"])}
        mpps = {t: float(c["mpp"][i]) for i, t in enumerate(c["ids"])}
        lines = probs_to_lines(probs, mpps, post, workers=5)
        al = json.loads((area / "ALIGN.json").read_text())
        labels = {r["ID"]: parse_lines(r.get("geometry")) for r in read_rows(area / al["labels"], ("ID",))}
        n = shares(lines, labels)
        groups.setdefault(area.name.split("_")[0], np.zeros(4))
        groups[area.name.split("_")[0]] += n
        if len(c["ids"]) >= 1000:
            print(f"{area.name:16s} {len(c['ids']):6d} {100 * n[1] / max(n[0], 1):39.1f}% {100 * n[2] / max(n[1], 1):21.1f}% {100 * n[3] / max(n[1], 1):11.1f}%", flush=True)
    print("--- by city")
    for g, n in sorted(groups.items(), key=lambda kv: -kv[1][0]):
        print(f"{g:16s} {'':6s} {100 * n[1] / max(n[0], 1):39.1f}% {100 * n[2] / max(n[1], 1):21.1f}% {100 * n[3] / max(n[1], 1):11.1f}%")
    tot = sum(groups.values())
    print(f"{'external, all':16s} {'':6s} {100 * tot[1] / tot[0]:39.1f}% {100 * tot[2] / tot[1]:21.1f}% {100 * tot[3] / tot[1]:11.1f}%")
    print("competition tiles (out-of-fold, tools/align_roads.py): within 4 px 68.4%, within 2 px 41.5%")


if __name__ == "__main__":
    main()
