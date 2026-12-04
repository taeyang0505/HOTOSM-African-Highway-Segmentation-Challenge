"""Copy the tile-presence probabilities of plain caches into a context cache (which has none).

    python -I tools/add_presence.py --ctx ctx.npz --plain plain_a.npz [plain_b.npz ...] --out ctx_with_presence.npz

Context inference runs on windows of several tiles, so the model's tile-presence head does not apply
there; the single-tile caches of the same model(s) have it. Several plain caches are averaged.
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
    ap.add_argument("--ctx", required=True)
    ap.add_argument("--plain", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    c = load_probs(args.ctx)
    total = np.zeros(len(c["ids"]), dtype=np.float64)
    for path in args.plain:
        p = load_probs(path)
        index = {t: k for k, t in enumerate(p["ids"])}
        missing = [t for t in c["ids"] if t not in index]
        if missing:
            raise SystemExit(f"{path}: {len(missing)} tiles of the context cache are missing, e.g. {missing[:3]}")
        total += np.array([p["presence"][index[t]] for t in c["ids"]], dtype=np.float64)
    presence = (total / len(args.plain)).astype(np.float32)
    save_probs(args.out, c["ids"], c["probs"], presence, c["mpp"], margin=c["margin"], present=c["present"])
    print(f"{args.out}: presence added for {len(c['ids'])} tiles (mean {float(np.nanmean(presence)):.3f})")


if __name__ == "__main__":
    main()
