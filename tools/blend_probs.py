"""Average probability caches of the same tiles (model ensembling).

    python -I tools/blend_probs.py --probs a.npz b.npz [--weights 1 1] --out blend.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotroad.infer import load_probs, save_probs  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True)
    ap.add_argument("--weights", nargs="*", type=float)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    weights = args.weights or [1.0] * len(args.probs)
    if len(weights) != len(args.probs):
        raise SystemExit("--weights must match --probs")
    first = load_probs(args.probs[0])
    order = {t: k for k, t in enumerate(first["ids"])}
    total = first["probs"].astype(np.float32) * weights[0]
    pres = first["presence"].astype(np.float32) * weights[0]
    for path, w in zip(args.probs[1:], weights[1:]):
        cache = load_probs(path)
        if set(cache["ids"]) != set(order):
            raise SystemExit(f"{path}: different tiles from {args.probs[0]}")
        if cache["margin"] != first["margin"] or cache["probs"].shape[1:] != first["probs"].shape[1:]:
            raise SystemExit(f"{path}: different context margin or shape from {args.probs[0]}")
        idx = np.array([order[t] for t in cache["ids"]])
        total[idx] += cache["probs"].astype(np.float32) * w
        pres[idx] += cache["presence"].astype(np.float32) * w
    norm = float(sum(weights))
    save_probs(args.out, first["ids"], total / norm / 255.0, None if np.isnan(pres).all() else pres / norm, first["mpp"],
               margin=first["margin"], present=first["present"])
    print(f"blended {len(args.probs)} caches over {len(order)} tiles -> {args.out}")


if __name__ == "__main__":
    main()
