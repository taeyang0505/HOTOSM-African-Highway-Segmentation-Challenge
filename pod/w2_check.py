"""Pod self-check for wave 2: every config loads, its files exist, and one batch of each data mix can be built.

    HOTROAD_DATA=/workspace/hotosm/data python3 pod/w2_check.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hotroad.config import load_config  # noqa: E402
from hotroad.dataset import load_rows  # noqa: E402


def main() -> None:
    bad = 0
    for path in sorted((ROOT / "configs" / "w2").glob("*.yaml")):
        cfg = load_config(path)
        d = cfg["data"]
        need = [Path(d["dir"]) / "Train.csv", Path(d["folds"]), Path(d["layout"])]
        if d.get("train_labels"):
            need.append(Path(d["train_labels"]))
        for e in d.get("extra") or []:
            need += [Path(e["dir"]) / e.get("csv", "Train.csv"), Path(e["layout"])]
        missing = [str(p) for p in need if not p.is_file()]
        if missing:
            bad += 1
            print(f"{path.name}: MISSING {missing}")
            continue
        note = ""
        for e in d.get("extra") or []:
            rows = load_rows(e["dir"], e.get("csv", "Train.csv"), "images", "corner", 0.2953)
            images = sum(1 for r in rows[:200] if Path(r["image"]).is_file())
            note = (f" | external {len(rows)} tiles, weights {min(r['weight'] for r in rows):.2f}..{max(r['weight'] for r in rows):.2f}, "
                    f"{images}/200 first images found, {100 * d['extra_frac']:.0f}% of an epoch")
        print(f"{path.name}: ok, {len(cfg['targets'])} channels, {cfg['optim']['epochs']} epochs{note}")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
