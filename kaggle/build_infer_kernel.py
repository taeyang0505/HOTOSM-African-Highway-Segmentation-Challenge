"""Build a Kaggle script kernel that only predicts: context inference with checkpoints of earlier kernels.

    python kaggle/build_infer_kernel.py --slug hotroad-ctx-a --sources hotroad-r1-folds hotroad-r2-f0 \
        --tta d4 --keep 64 [--plain]
    kaggle kernels push -p ~/대회_data/HOTOSM/kaggle/kernels/hotroad-ctx-a

The outputs of the source kernels are mounted read-only under /kaggle/input/<slug>/; every
runs/<name>_f<K>/best.pt found there is used. For each checkpoint the script writes
  ctx/<name>_f<K>/val_ctx.npz   validation fold K, each tile predicted inside its neighbourhood
  ctx/<name>_f<K>/test_ctx.npz  the test tiles, the same way
(tools/infer_stitch.py; --keep pixels of surroundings are stored for the post-processing).
With --plain the ordinary single-tile test/validation caches are written as well (test_probs.npz, val_tta.npz).

NOTE (rules): test_ctx.npz combines neighbouring test tiles in one forward pass. Whether a submission
built from it is entered is the user's decision - see docs/STATUS.md section 4.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_kernel import DATA, DATASET, OWNER, bundle  # noqa: E402

RUNNER = r'''
import base64, glob, io, os, re, shutil, subprocess, sys, time, zipfile

TTA, KEEP, PLAIN, ONLY, WINDOW = __TTA__, __KEEP__, __PLAIN__, __ONLY__, __WINDOW__
TTA = os.environ.get("HOTROAD_TTA", TTA)                       # local dry runs only
LIMIT = int(os.environ.get("HOTROAD_LIMIT", "0"))             # local dry runs only: largest N tile groups
EXPECT = int(os.environ.get("HOTROAD_EXPECT_IMAGES", "11794"))
INPUT = os.environ.get("HOTROAD_INPUT", "/kaggle/input")
WORK = os.environ.get("HOTROAD_WORK", "/kaggle/working")
TEMP = os.environ.get("HOTROAD_TEMP", "/tmp/hotroad")

code = f"{WORK}/code"
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE_B64))).extractall(code)

if not glob.glob(f"{INPUT}/**/Train.csv", recursive=True):
    for archive in glob.glob(f"{INPUT}/**/*.zip", recursive=True):
        print("extracting", archive)
        zipfile.ZipFile(archive).extractall(f"{TEMP}/raw")
roots = [INPUT, f"{TEMP}/raw"]
data = f"{TEMP}/zindi"
os.makedirs(f"{data}/images", exist_ok=True)
for name in ("Train.csv", "Test.csv", "SampleSubmission.csv"):
    hits = [h for r in roots for h in glob.glob(f"{r}/**/{name}", recursive=True)]
    if not hits:
        raise SystemExit(f"{name} not found under {roots}")
    shutil.copy(hits[0], f"{data}/{name}")
count = 0
for r in roots:
    for png in glob.glob(f"{r}/**/images/*.png", recursive=True):
        dst = f"{data}/images/{os.path.basename(png)}"
        if not os.path.lexists(dst):
            os.symlink(png, dst)
            count += 1
print(count, "images linked")
if count != EXPECT:
    raise SystemExit(f"expected {EXPECT} images, found {count}")

ckpts = sorted(glob.glob(f"{INPUT}/**/runs/*/best.pt", recursive=True))
# all-data runs (fold -1) have no validation and save last.pt only
ckpts += sorted(p for p in glob.glob(f"{INPUT}/**/runs/*_f-1/last.pt", recursive=True)
                if not os.path.exists(os.path.join(os.path.dirname(p), "best.pt")))
print("checkpoints:", ckpts)
if not ckpts:
    raise SystemExit("no checkpoints found in the kernel sources")

def run(args):
    print("+", " ".join(args), flush=True)
    return subprocess.run(args).returncode

folds, layout = f"{code}/folds_spatial.csv", f"{code}/layout.csv"
failed = []
for ckpt in ckpts:
    name = os.path.basename(os.path.dirname(ckpt))
    if ONLY and name not in ONLY:
        continue
    fold = int(re.search(r"_f(-?\d+)$", name).group(1))          # -1 = trained on all data
    out = f"{WORK}/ctx/{name}"
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    common = [sys.executable, f"{code}/tools/infer_stitch.py", "--ckpt", ckpt, "--data-dir", data, "--layout", layout,
              "--window", str(WINDOW), "--keep", str(KEEP), "--tta", TTA, "--batch-size", "8"]
    if LIMIT:
        common += ["--limit-components", str(LIMIT)]
    rc = run(common + ["--folds", folds, "--fold", str(fold), "--out", f"{out}/val_ctx.npz"]) if fold >= 0 else 0
    if rc == 0:
        rc = run(common + ["--csv", "Test.csv", "--out", f"{out}/test_ctx.npz"])
    if rc == 0 and PLAIN and fold >= 0:
        plain = [sys.executable, f"{code}/tools/infer.py", "--ckpt", ckpt, "--data-dir", data, "--tta", "d4", "--workers", "4"]
        rc = run(plain + ["--csv", "Train.csv", "--folds", folds, "--fold", str(fold), "--out", f"{out}/val_tta.npz"])
        if rc == 0:
            rc = run(plain + ["--csv", "Test.csv", "--out", f"{out}/test_probs.npz"])
    print(f"=== {name}: {'ok' if rc == 0 else 'FAILED'} in {(time.time() - t0) / 60:.1f} min", flush=True)
    if rc != 0:
        failed.append(name)
shutil.rmtree(code, ignore_errors=True)
if failed:
    raise SystemExit(f"failed: {failed}")
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--sources", nargs="+", required=True, help="kernel slugs whose outputs hold runs/<name>/best.pt")
    ap.add_argument("--only", nargs="*", default=[], help="run names to use (default: every checkpoint found)")
    ap.add_argument("--tta", default="d4")
    ap.add_argument("--keep", type=int, default=64)
    ap.add_argument("--window", type=int, default=2, help="stitching window side in tiles (tools/infer_stitch.py)")
    ap.add_argument("--plain", action="store_true")
    args = ap.parse_args()
    out = DATA / "kaggle" / "kernels" / args.slug
    out.mkdir(parents=True, exist_ok=True)
    script = (f'CODE_B64 = "{bundle()}"\n' + RUNNER.replace("__TTA__", repr(args.tta)).replace("__KEEP__", repr(args.keep))
              .replace("__PLAIN__", repr(bool(args.plain))).replace("__ONLY__", repr(list(args.only)))
              .replace("__WINDOW__", repr(int(args.window))))
    (out / "run.py").write_text(script, encoding="utf-8")
    meta = {"id": f"{OWNER}/{args.slug}", "title": args.slug, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": False,
            "dataset_sources": [DATASET], "competition_sources": [],
            "kernel_sources": [f"{OWNER}/{s}" for s in args.sources]}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{out}: run.py {len(script) / 1024:.0f} KB, sources {args.sources}, tta {args.tta}, keep {args.keep}")


if __name__ == "__main__":
    main()
