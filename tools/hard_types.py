"""Which kinds of tile does the model get wrong, and which external tiles look like them?

    python -I tools/hard_types.py --ckpt r1_f1/best.pt --lines lines_r1_v4.pkl --data-dir DATA/zindi \
        --out DATA/eda/hard_types [--ext DATA/external/_merged] [--k 20]

1. Every competition training tile gets a descriptor: the pooled deepest features of a trained road model's encoder
   (what the model itself "sees"). The descriptors are grouped into --k kinds of tile (k-means on 32 principal axes).
2. For each kind, from the out-of-fold predictions (--lines: the cache of tools/exp_junction_nodes.py): how much labelled
   road is missed, how much drawn road has no label, and the kind's share of all such errors on test-like tiles
   (city-weighted). That is where the score is lost.
3. --ext: external tiles are given the kind of the nearest centre and a sampling weight
       weight = (share of the errors in that kind) / (share of the external tiles in that kind), clipped to 0.25..4,
   so training draws more of the kinds the model fails on and less of what it already handles. Written to
   <ext>/Train_weighted.csv (Train.csv keeps weight 1). Only training tiles and their labels are used - no test image enters this.

Outputs: <out>.csv (table per kind), <out>.png (example tiles of the kinds that cost most), <out>.npz (centres, PCA).
"""
from __future__ import annotations

import argparse
import csv
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy import ndimage
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.dataset import RoadDataset, load_rows  # noqa: E402
from hotroad.infer import get_device, load_checkpoint  # noqa: E402
from hotroad.io import imread_rgb  # noqa: E402
from hotroad.scorer_raster import draw_mask  # noqa: E402


@torch.no_grad()
def describe(model, rows, device, batch: int = 64, workers: int = 4) -> np.ndarray:
    loader = DataLoader(RoadDataset(rows, [{"w_m": 6.0}], train=False), batch_size=batch, shuffle=False, num_workers=workers)
    out = []
    for b in loader:
        feats = model.encoder(b["x"].to(device))
        out.append(torch.cat([feats[-1].float().mean((2, 3)), feats[-2].float().mean((2, 3))], 1).cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--lines", required=True, help="pickle with pred / refs / mpps / w of the out-of-fold tiles")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ext", help="merged external set: its Train.csv gets a weight column")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    device = get_device()
    model, cfg = load_checkpoint(args.ckpt, device)
    model.eval()
    data = pickle.loads(Path(args.lines).read_bytes())
    pred, refs, mpps, w = data["pred"], data["refs"], data["mpps"], data["w"]
    rows = [r for r in load_rows(args.data_dir, "Train.csv", "images", "corner", 0.2953) if r["id"] in pred]
    emb_path = Path(args.out + "_emb.npy")
    if emb_path.is_file():
        emb = np.load(emb_path)
    else:
        emb = describe(model, rows, device)
        np.save(emb_path, emb)
    mean, std = emb.mean(0), emb.std(0) + 1e-6
    pca = PCA(32, random_state=args.seed).fit((emb - mean) / std)
    z = pca.transform((emb - mean) / std)
    km = KMeans(args.k, n_init=10, random_state=args.seed).fit(z)
    kind = km.labels_

    # ---- errors per tile (metres): labelled road with no prediction within 4 m, drawn road with no label within 4 m
    stats = np.zeros((len(rows), 4))                         # label m, missed m, drawn m, false m
    for i, r in enumerate(rows):
        t = r["id"]
        rm, pm = draw_mask(refs[t], 256, 256), draw_mask(pred[t], 256, 256)
        near = 4.0 / mpps[t]
        missed = rm.sum() if not pm.any() else (ndimage.distance_transform_edt(~pm)[rm] > near).sum()
        false = pm.sum() if not rm.any() else (ndimage.distance_transform_edt(~rm)[pm] > near).sum()
        stats[i] = np.array([rm.sum(), missed, pm.sum(), false]) * mpps[t]
    wt = np.array([w[r["id"]] for r in rows])
    err = wt * (stats[:, 1] + stats[:, 3])
    table = []
    for c in range(args.k):
        m = kind == c
        table.append({"kind": c, "tiles": int(m.sum()), "share_tiles": float(wt[m].sum() / wt.sum()),
                      "label_m_per_tile": float((wt[m] * stats[m, 0]).sum() / wt[m].sum()),
                      "missed_share": float((wt[m] * stats[m, 1]).sum() / max((wt[m] * stats[m, 0]).sum(), 1e-9)),
                      "false_share": float((wt[m] * stats[m, 3]).sum() / max((wt[m] * stats[m, 2]).sum(), 1e-9)),
                      "share_errors": float(err[m].sum() / err.sum())})
    table.sort(key=lambda d: -d["share_errors"])
    print(f"{len(rows)} out-of-fold tiles in {args.k} kinds; overall missed {100 * (wt * stats[:, 1]).sum() / (wt * stats[:, 0]).sum():.1f}% of the "
          f"labelled length, {100 * (wt * stats[:, 3]).sum() / (wt * stats[:, 2]).sum():.1f}% of the drawn length has no label")
    print(f"{'kind':>4s} {'tiles':>6s} {'of tiles':>9s} {'label m/tile':>13s} {'missed':>7s} {'false':>7s} {'of all errors':>14s} {'errors vs tiles':>16s}")
    for d in table:
        print(f"{d['kind']:4d} {d['tiles']:6d} {100 * d['share_tiles']:8.1f}% {d['label_m_per_tile']:13.0f} {100 * d['missed_share']:6.1f}% "
              f"{100 * d['false_share']:6.1f}% {100 * d['share_errors']:13.1f}% {d['share_errors'] / max(d['share_tiles'], 1e-9):15.2f}x")
    with open(args.out + ".csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(table[0]))
        wr.writeheader()
        wr.writerows(table)
    np.savez(args.out + ".npz", mean=mean, std=std, components=pca.components_, pca_mean=pca.mean_, centres=km.cluster_centers_,
             share_errors=np.array([next(d["share_errors"] for d in table if d["kind"] == c) for c in range(args.k)]))

    # ---- figure: the kinds that cost most, six tiles each (nearest to the centre), label in white, prediction in yellow
    panels = []
    for d in table[:6]:
        c = d["kind"]
        idx = np.nonzero(kind == c)[0]
        idx = idx[np.argsort(np.linalg.norm(z[idx] - km.cluster_centers_[c], axis=1))[:6]]
        cells = []
        for i in idx:
            t = rows[int(i)]["id"]
            img = cv2.resize(imread_rgb(rows[int(i)]["image"]), (384, 384), interpolation=cv2.INTER_CUBIC)
            img = (img * 0.85).astype(np.uint8)
            for lines, colour in ((refs[t], (255, 255, 255)), (pred[t], (255, 220, 0))):
                for ln in lines:
                    cv2.polylines(img, [np.round(np.asarray(ln) * 1.5 * 8).astype(np.int32).reshape(-1, 1, 2)], False, colour, 2, cv2.LINE_AA, 3)
            cells.append(img)
        strip = np.concatenate(cells, 1)
        head = np.full((40, strip.shape[1], 3), 34, np.uint8)
        cv2.putText(head, f"kind {c}: {100 * d['share_tiles']:.0f}% of tiles, {100 * d['share_errors']:.0f}% of the errors - "
                          f"missed {100 * d['missed_share']:.0f}% of labelled road, {100 * d['false_share']:.0f}% of drawn road has no label",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (235, 235, 235), 2, cv2.LINE_AA)
        panels += [head, strip]
    cv2.imwrite(args.out + ".png", cv2.cvtColor(np.concatenate(panels, 0), cv2.COLOR_RGB2BGR))
    print(f"{args.out}.png: white = label, yellow = prediction")

    # ---- external tiles: kind and weight
    if args.ext:
        ext = Path(args.ext)
        ext_rows = load_rows(ext, "Train.csv", "images", "corner", 0.2953, labels=False)
        e = describe(model, ext_rows, device)
        ze = ((e - mean) / std - pca.mean_) @ pca.components_.T
        ek = np.argmin(((ze[:, None, :] - km.cluster_centers_[None]) ** 2).sum(2), axis=1)
        share_err = np.array([next(d["share_errors"] for d in table if d["kind"] == c) for c in range(args.k)])
        share_ext = np.bincount(ek, minlength=args.k) / len(ek)
        weight_of = np.clip(share_err / np.maximum(share_ext, 1e-4), 0.25, 4.0)
        print(f"\n{len(ext_rows)} external tiles. kind: share of errors / share of external tiles -> weight")
        for d in table:
            c = d["kind"]
            print(f"  {c:3d}: {100 * share_err[c]:5.1f}% / {100 * share_ext[c]:5.1f}% -> {weight_of[c]:.2f}")
        with (ext / "Train.csv").open(encoding="utf-8", newline="") as fh:
            src = list(csv.DictReader(fh))
        by_id = {r["id"]: float(weight_of[k]) for r, k in zip(ext_rows, ek)}
        kind_of = {r["id"]: int(k) for r, k in zip(ext_rows, ek)}
        fields = [f for f in src[0] if f not in ("weight", "kind")] + ["weight", "kind"]
        with (ext / "Train_weighted.csv").open("w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=fields)
            wr.writeheader()
            for r in src:
                wr.writerow({**{f: r.get(f, "") for f in fields}, "weight": f"{by_id[r['ID']]:.3f}", "kind": kind_of[r["ID"]]})
        print(f"weights written to {ext / 'Train_weighted.csv'} (Train.csv keeps weight 1)")


if __name__ == "__main__":
    main()
