"""Write the wave-2 (data-side) experiment configs, configs/w2/*.yaml, from the tuned wave-1 recipes.

    python -I tools/make_w2_configs.py

Every config is a wave-1 recipe plus named data-side changes; the first comment line of each file says which.
Paths use ${HOTROAD_DATA} (hotroad/config.py), so the same file runs on the Mac, a pod and Kaggle.

  ext30 / ext50   external tiles (OpenAerialMap imagery + OSM roads, DATA/external/_merged) are that share of every epoch
  w               ... drawn with the hard-kind weights of tools/hard_types.py (Train_weighted.csv) instead of uniformly
  s               ... only from areas whose OSM detail matches the competition's (Train_style.csv, tools/external_merge.py)
  occ             stretches of labelled road covered with roof / tree texture (aug.occlude_prob 0.5)
  jct             a third output channel trained on the label's junctions
  r               ... with the external lines moved onto the roads (Train*_roads.csv, tools/align_roads.py --tile-only)
  al              competition training labels moved onto the imagery (Train_aligned_field.csv)
  alr             the same, but road by road instead of tile by tile (Train_aligned_roads.csv, tools/align_roads.py)
"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
D = "${HOTROAD_DATA}"
BASES = {"x": "w1/base.yaml", "hiera": "w1/hiera_bp_t.yaml", "dinov2": "w1/dinov2_b_t.yaml", "r2": "r2m_cnxs_x15.yaml"}
MODEL = {"x": "ConvNeXt-tiny (w1/base)", "hiera": "SAM 2 Hiera-B+ (w1/hiera_bp_t)", "dinov2": "DINOv2 ViT-B (w1/dinov2_b_t)",
         "r2": "ConvNeXt-small x1.5 input (r2m_cnxs_x15)"}
TEXT = {"ext30": "30% of every epoch is external tiles (uniform draw)", "ext50": "50% of every epoch is external tiles (uniform draw)",
        "ext30s": "30% of every epoch is external tiles, only from areas mapped in the competition's level of detail (Train_style.csv)", "ext30w": "30% of every epoch is external tiles drawn with hard-kind weights",
        "ext30sr": "30% of every epoch is external tiles from the areas mapped in the competition's level of detail, their lines moved onto the roads (Train_style_roads.csv)",
        "ext30wr": "30% of every epoch is external tiles drawn with hard-kind weights, their lines moved onto the roads (Train_weighted_roads.csv)",
        "ext50w": "50% of every epoch is external tiles drawn with hard-kind weights", "occ": "road-occlusion augmentation (occlude_prob 0.5)",
        "jct": "junction channel (third output)", "al": "aligned competition labels (Train_aligned_field.csv)",
        "alr": "road-level aligned competition labels (Train_aligned_roads.csv, tools/align_roads.py)"}
RUNS = [("x", ["ext30sr"]), ("x", ["ext30wr"]), ("x", ["ext30sr", "alr"]), ("x", []), ("x", ["alr"]), ("x", ["al"]), ("x", ["ext30s", "alr"]), ("hiera", ["alr"]), ("x", ["ext30"]), ("x", ["ext50"]), ("x", ["ext30s"]), ("x", ["ext30w"]), ("x", ["ext50w"]), ("x", ["occ"]), ("x", ["jct"]), ("x", ["ext30w", "occ", "jct"]),
        ("x", ["ext30w", "occ", "jct", "al"]), ("x", ["ext30w", "al"]),
        ("hiera", ["ext30w"]), ("hiera", ["ext30w", "occ", "jct", "al"]),
        ("dinov2", ["ext30w"]), ("dinov2", ["ext30w", "occ", "jct", "al"]),
        ("r2", ["ext30w"]), ("r2", ["ext30w", "occ", "jct", "al"])]


def name_of(model: str, parts) -> str:
    if not parts:
        return f"{model}_base"                        # control: the wave-1 recipe, nothing changed
    if set(parts) == {"ext30w", "occ", "jct", "al"}:
        return f"{model}_all_al"
    if set(parts) == {"ext30w", "occ", "jct"}:
        return f"{model}_all"
    return f"{model}_" + "_".join(parts)


def main() -> None:
    out = ROOT / "configs" / "w2"
    out.mkdir(parents=True, exist_ok=True)
    for model, parts in RUNS:
        cfg = copy.deepcopy(yaml.safe_load((ROOT / "configs" / BASES[model]).read_text()))
        name = name_of(model, parts)
        cfg["out_dir"] = f"{D}/runs/w2_{name}_f0"
        cfg["data"].update({"dir": f"{D}/zindi", "folds": f"{D}/zindi/folds_spatial.csv", "layout": f"{D}/eda/layout.csv"})
        cfg["data"].pop("train_labels", None)
        for part in parts:
            if part.startswith("ext"):
                cfg["data"]["extra_frac"] = int(part[3:5]) / 100
                kind = part[5:]                                 # "", s, w + optional r (labels moved onto the roads)
                csv_name = {"": "Train", "s": "Train_style", "w": "Train_weighted"}[kind.rstrip("r")] + ("_roads" if kind.endswith("r") else "") + ".csv"
                cfg["data"]["extra"] = [{"dir": f"{D}/external/_merged", "csv": csv_name,
                                         "layout": f"{D}/external/_merged/layout.csv", "name": "external"}]
            elif part == "occ":
                cfg.setdefault("aug", {})["occlude_prob"] = 0.5
            elif part == "jct":
                cfg["targets"] = list(cfg["targets"]) + [{"kind": "junction", "r_m": 2.5}]
                cfg.setdefault("loss", {}).update({"channel_weights": [0.5, 0.5, 0.25], "normalise_channels": False})
            elif part == "al":
                cfg["data"]["train_labels"] = f"{D}/zindi/Train_aligned_field.csv"
            elif part == "alr":
                cfg["data"]["train_labels"] = f"{D}/zindi/Train_aligned_roads.csv"
        head = (f"# {MODEL[model]} + " + ("; ".join(TEXT[p] for p in parts) if parts else "nothing (control run for the wave-2 comparisons)") + ".\n"
                "# Wave 2 (data side), fold 0. Written by tools/make_w2_configs.py - edit there, not here.\n")
        (out / f"{name}.yaml").write_text(head + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
        print(name)


if __name__ == "__main__":
    main()
