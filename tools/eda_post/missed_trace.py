"""What does the model say where it missed a labelled road? Trace = strongest probability within 5 px of the label line.

Missed = label line pixel with no final predicted line within 4 m. Also: how many pixels with the same trace level
are NOT on a label (so drawing every place with that trace would add that many false roads)."""
import sys
from pathlib import Path
import numpy as np
import yaml
from scipy import ndimage
ROOT = Path("/Users/hongtaeyang/Desktop/대회/HOTOSM")
sys.path.insert(0, str(ROOT))
from hotroad.infer import load_probs
from hotroad.io import parse_lines, read_rows, to_float
from hotroad.postprocess import PostCfg, probs_to_lines
from hotroad.scorer_raster import draw_mask
from hotroad.testlike import city_weights, interior_tiles, read_folds, read_layout
D = Path.home() / "대회_data" / "HOTOSM"
EDGES = np.array([0, 0.02, 0.05, 0.1, 0.2, 0.4, 1.0001])


def run(name, paths, post, labels, test_mpp):
    probs, mpps, pres, present, margin = {}, {}, {}, {}, 0
    for p in paths:
        c = load_probs(p); margin = int(c["margin"])
        for i, t in enumerate(c["ids"]):
            probs[t], mpps[t], pres[t] = c["probs"][i], float(c["mpp"][i]), float(c["presence"][i])
            if c["present"] is not None:
                present[t] = c["present"][i]
    inside = interior_tiles(probs, read_layout(D / "eda" / "layout.csv"), read_folds(D / "zindi" / "folds_spatial.csv")[0])
    keep = [t for t in probs if inside[t]]
    lines = probs_to_lines({t: probs[t] for t in keep}, mpps, post, workers=6, presence=pres, margin=margin, present=present or None)
    w, _ = city_weights({t: mpps[t] for t in keep}, test_mpp)
    hist = np.zeros((2, len(EDGES) - 1)); n_label = n_missed = 0.0
    for t in keep:
        ref = draw_mask(labels[t], 256, 256)
        pm = draw_mask(lines[t], 256, 256)
        d_pred = ndimage.distance_transform_edt(~pm) * mpps[t] if pm.any() else np.full((256, 256), 1e9)
        nar = probs[t][1, margin:margin + 256, margin:margin + 256].astype(np.float32) / 255.0
        trace = ndimage.maximum_filter(nar, size=11)
        far = d_pred > 4.0
        d_ref = ndimage.distance_transform_edt(~ref) * mpps[t] if ref.any() else np.full((256, 256), 1e9)
        missed = ref & far
        n_label += w[t] * ref.sum(); n_missed += w[t] * missed.sum()
        hist[0] += w[t] * np.histogram(trace[missed], EDGES)[0]
        # places that carry the same trace but have no label within 4 m: thin them to line-like counts with the ridge of the narrow map
        ridge = (nar == trace) & far & (d_ref > 4.0) & (nar >= 0.02)
        hist[1] += w[t] * np.histogram(nar[ridge], EDGES)[0]
    print(f"\n{name}: {len(keep)} tiles; missed label pixels = {100 * n_missed / n_label:.1f}% of all label pixels")
    print("  strongest narrow-channel probability within 5 px   share of the missed label pixels")
    for a, b, h in zip(EDGES[:-1], EDGES[1:], hist[0]):
        print(f"    {a:4.2f} .. {min(b, 1):4.2f}   {100 * h / hist[0].sum():5.1f}%")
    print(f"  ridge pixels of the same map with no label within 4 m (probability >= 0.02): {hist[1].sum():.0f} "
          f"vs missed label pixels with a trace >= 0.02: {hist[0][1:].sum():.0f}  -> {hist[1].sum() / max(hist[0][1:].sum(), 1):.1f} false per true")


def main():
    post = PostCfg.from_dict(yaml.safe_load(open(ROOT / "configs" / "post_ctx_v4.yaml")))
    labels = {r["ID"]: parse_lines(r.get("geometry")) for r in read_rows(D / "zindi" / "Train.csv", ("ID",))}
    test_mpp = [to_float(r.get("metres_per_pixel"), 0.2953) for r in read_rows(D / "zindi" / "Test.csv", ("ID",))]
    run("ConvNeXt-tiny, 5 folds", [D / "runs" / "oof_r1_ctxp" / f"f{k}.npz" for k in range(5)], post, labels, test_mpp)
    run("ConvNeXt-tiny, fold 0", [D / "runs" / "oof_r1_ctxp" / "f0.npz"], post, labels, test_mpp)
    run("4-model ensemble (sub09 mix), fold 0", [D / "runs" / "ens_f0_BRHV_1121.npz"], post, labels, test_mpp)


if __name__ == "__main__":
    main()
