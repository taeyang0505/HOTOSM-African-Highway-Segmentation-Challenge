"""Fold 0: where does the model trained with external tiles differ from the control? Per kind of tile (tools/hard_types.py)."""
import os, pickle, sys
from pathlib import Path
import numpy as np, yaml
from scipy import ndimage
R = Path("/Users/hongtaeyang/Desktop/대회/HOTOSM"); sys.path.insert(0, str(R))
from hotroad.dataset import load_rows
from hotroad.infer import load_probs
from hotroad.io import parse_lines, read_rows, to_float
from hotroad.postprocess import PostCfg, probs_to_lines
from hotroad.scorer_raster import draw_mask
from hotroad.testlike import city_weights, interior_tiles, read_folds, read_layout
D = Path(os.path.expanduser("~/대회_data/HOTOSM"))


def main():
    z = np.load(D / "eda/hard_types.npz"); emb = np.load(D / "eda/hard_types_emb.npy")
    oof = pickle.loads((D / "eda/oof/lines_r1_v4.pkl").read_bytes())
    rows = [r for r in load_rows(str(D / "zindi"), "Train.csv", "images", "corner", 0.2953) if r["id"] in oof["pred"]]
    assert len(rows) == len(emb)
    p = ((emb - z["mean"]) / z["std"] - z["pca_mean"]) @ z["components"].T
    kind = dict(zip([r["id"] for r in rows], np.argmin(((p[:, None] - z["centres"][None]) ** 2).sum(2), 1)))
    labels = {r["ID"]: parse_lines(r.get("geometry")) for r in read_rows(D / "zindi/Train.csv", ("ID",))}
    test_mpp = [to_float(r.get("metres_per_pixel"), 0.2953) for r in read_rows(D / "zindi/Test.csv", ("ID",))]
    post = PostCfg.from_dict(yaml.safe_load((R / "configs/post_ctx_v4.yaml").read_text()))
    fold, _ = read_folds(D / "zindi/folds_spatial.csv"); layout = read_layout(D / "eda/layout.csv")
    res = {}
    for name in sys.argv[1:]:
        path = Path(name) if name.endswith(".npz") else D / f"runs/pod3/w2_{name}_f0/val_ctx_best.npz"     # a pod run name or a cache
        name = name if not name.endswith(".npz") else Path(name).parent.name.replace("w2_", "").replace("_f0", "")[:9]
        c = load_probs(str(path))
        probs = dict(zip(c["ids"], c["probs"])); mpps = {t: float(m) for t, m in zip(c["ids"], c["mpp"])}
        pres = {t: float(v) for t, v in zip(c["ids"], c["presence"])}
        present = dict(zip(c["ids"], c["present"])) if c["present"] is not None else None
        lines = probs_to_lines(probs, mpps, post, workers=6, presence=pres, margin=c["margin"], present=present)
        inside = interior_tiles(probs, layout, fold); keep = [t for t in probs if inside[t]]
        w, _ = city_weights({t: mpps[t] for t in keep}, test_mpp)
        st = {}
        for t in keep:
            rm, pm = draw_mask(labels[t], 256, 256), draw_mask(lines[t], 256, 256); near = 4.0 / mpps[t]
            missed = rm.sum() if not pm.any() else (ndimage.distance_transform_edt(~pm)[rm] > near).sum()
            false = pm.sum() if not rm.any() else (ndimage.distance_transform_edt(~rm)[pm] > near).sum()
            st[t] = np.array([rm.sum(), missed, pm.sum(), false]) * mpps[t] * w[t]
        res[name] = st
    names = list(res); keep = list(res[names[0]])
    print(f"{len(keep)} interior fold-0 tiles; city-weighted metres. missed = labelled road with no drawn line within 4 m; false = drawn with no label within 4 m")
    head = f"{'kind':>5s} {'tiles':>5s} {'label m':>8s}"
    for n in names: head += f" | {n:>9s} missed  false m"
    print(head)
    def line(tag, ts):
        s = f"{tag:>5s} {len(ts):5d} {sum(res[names[0]][t][0] for t in ts):8.0f}"
        for n in names:
            a = np.sum([res[n][t] for t in ts], 0)
            s += f" | {100 * a[1] / max(a[0], 1e-9):15.1f}% {a[3]:8.0f}"
        return s
    order = sorted(set(kind[t] for t in keep), key=lambda k: -sum(res[names[0]][t][1] + res[names[0]][t][3] for t in keep if kind[t] == k))
    for k in order:
        print(line(str(k), [t for t in keep if kind[t] == k]))
    print(line("all", keep))
    for n in names:
        a = np.sum([res[n][t] for t in keep], 0)
        print(f"{n}: missed {a[1]:.0f} m of {a[0]:.0f} ({100*a[1]/a[0]:.1f}%), drawn {a[2]:.0f} m, false {a[3]:.0f} m ({100*a[3]/a[2]:.1f}%)")


if __name__ == "__main__":
    main()
