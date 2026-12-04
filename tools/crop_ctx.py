"""Drop the context margin of a context cache (tools/infer_mosaic.py --keep), leaving plain tile caches.

    python -I tools/crop_ctx.py --probs val_ctx64.npz --out val_ctx64_crop.npz [--keep 16]

With --keep N a narrower margin is kept instead. Used to compare post-processing with and without
the surroundings on exactly the same probabilities.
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
    ap.add_argument("--probs", required=True)
    ap.add_argument("--keep", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    c = load_probs(args.probs)
    cut = c["margin"] - args.keep
    if cut < 0:
        raise SystemExit(f"the cache only keeps {c['margin']} px")
    probs = c["probs"][:, :, cut:c["probs"].shape[2] - cut, cut:c["probs"].shape[3] - cut] if cut else c["probs"]
    pres = None if np.isnan(c["presence"]).all() else c["presence"]
    save_probs(args.out, c["ids"], np.ascontiguousarray(probs), pres, c["mpp"], margin=args.keep,
               present=c["present"] if args.keep else None)
    print(f"{args.out}: {probs.shape}, margin {args.keep}")


if __name__ == "__main__":
    main()
