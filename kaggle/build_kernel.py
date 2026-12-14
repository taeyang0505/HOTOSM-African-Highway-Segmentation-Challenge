"""Build a self-contained Kaggle script kernel: the code travels inside the script.

    python kaggle/build_kernel.py --slug hotroad-r1-folds --jobs r1_cnxt.yaml:1:30 r1_cnxt.yaml:2:30
    kaggle kernels push -p ~/대회_data/HOTOSM/kaggle/kernels/hotroad-r1-folds

Each job is CONFIG:FOLD:EPOCHS[:MODE]. On Kaggle the script unpacks the code, assembles the data
folder from the private dataset, then for every job trains, predicts the validation fold
and the test tiles with 8-view TTA, and leaves the results in /kaggle/working/runs/.
MODE lean: context caches of the validation fold and the test tiles instead of the plain TTA caches.
MODE val:  context cache of the validation fold only, scored in the kernel (tools/lb_estimate.py, profile lb,
           configs/post_ctx_v4.yaml) - the leaderboard-style number appears in the kernel log.
MODE final: all-data run (fold -1, last.pt): context cache of the test tiles plus a tile-only 8-view TTA cache
           (test_probs.npz) for the non-context submission. Used for configs/final/* and w6/hiera_orient_all:
    python kaggle/build_kernel.py --slug hotroad-final-hiera-alrx-all --jobs final/hiera_alrx_all.yaml:-1:45:final
The kernel is private and only reads the private dataset hongtaeyang/hotosm-road-tiles, plus
hongtaeyang/hotosm-ext-v1 (external tiles, tools/external_merge.py) when a config mixes them in:
    python kaggle/build_kernel.py --slug hotroad-w2-ext30 --jobs w2/x_ext30.yaml:0:30:val
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("HOTOSM_DATA", Path.home() / "대회_data" / "HOTOSM"))
OWNER = os.environ.get("HOTOSM_KAGGLE_OWNER", "hongtaeyang")   # Kaggle account that owns the private datasets
DATASET = f"{OWNER}/hotosm-road-tiles"
DATASET_EXT = f"{OWNER}/hotosm-ext-v1"            # external tiles (tools/external_merge.py), zipped
# refined training labels a config may name (data.train_labels); longest names first. Train_aligned_roads(_x) were missing
# until 2026-12-04, so a config using them trained on Kaggle without its label file (external review)
LABEL_FILES = ("Train_aligned_roads_x.csv", "Train_aligned_roads.csv", "Train_aligned_field.csv", "Train_aligned.csv")

RUNNER = r'''
import base64, glob, io, os, shutil, subprocess, sys, time, zipfile
LABEL_FILES = ("Train_aligned_roads_x.csv", "Train_aligned_roads.csv", "Train_aligned_field.csv", "Train_aligned.csv")

JOBS = __JOBS__
DRY = os.environ.get("HOTROAD_DRY") == "1"
INPUT = os.environ.get("HOTROAD_INPUT", "/kaggle/input")
WORK = os.environ.get("HOTROAD_WORK", "/kaggle/working")
TEMP = os.environ.get("HOTROAD_TEMP", "/tmp/hotroad")

code = f"{WORK}/code"
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE_B64))).extractall(code)
print("code unpacked:", sorted(os.listdir(code)))

# --- data: one folder with Train.csv, Test.csv, SampleSubmission.csv and images/ -------------
EXT = __EXT__                                                   # a job mixes in the external tiles
EXT_SLUG = "hotosm-ext"                                         # part of the mount path of the external-tiles dataset


def comp_glob(pattern):
    """Competition files only: the external dataset also holds a Train.csv and an images folder."""
    return [h for h in glob.glob(pattern, recursive=True) if EXT_SLUG not in h]


if not comp_glob(f"{INPUT}/**/SampleSubmission.csv"):
    for archive in comp_glob(f"{INPUT}/**/*.zip"):                      # dataset kept the archives as files
        print("extracting", archive)
        zipfile.ZipFile(archive).extractall(f"{TEMP}/raw")
roots = [INPUT, f"{TEMP}/raw"]
data = f"{TEMP}/zindi"
os.makedirs(f"{data}/images", exist_ok=True)
for name in ("Train.csv", "Test.csv", "SampleSubmission.csv"):
    hits = [h for r in roots for h in comp_glob(f"{r}/**/{name}")]
    if not hits:
        raise SystemExit(f"{name} not found under {roots}")
    shutil.copy(hits[0], f"{data}/{name}")
count = 0
for r in roots:
    for png in comp_glob(f"{r}/**/images/*.png"):
        dst = f"{data}/images/{os.path.basename(png)}"
        if not os.path.lexists(dst):
            os.symlink(png, dst)
            count += 1
print(count, "images linked")
if os.path.exists(f"{code}/Test_pseudo.csv"):                 # pseudo-labels of the test tiles (data.extra in the config)
    shutil.copy(f"{code}/Test_pseudo.csv", f"{data}/Test_pseudo.csv")
    print("pseudo-labels copied")
if count != 11794 and not DRY:
    raise SystemExit(f"expected 11794 images, found {count}")

# external tiles: ${HOTROAD_DATA}/external/_merged of the configs (private dataset hotosm-ext-v1)
hd = f"{TEMP}/hd"
os.makedirs(f"{hd}/external", exist_ok=True)
os.environ["HOTROAD_DATA"] = hd
if os.path.exists(f"{code}/Train_unlabelled_roads.csv"):     # aux.ignore_csv of w7 configs (tools/find_unlabelled_roads.py)
    os.makedirs(f"{hd}/zindi", exist_ok=True)
    shutil.copy(f"{code}/Train_unlabelled_roads.csv", f"{hd}/zindi/Train_unlabelled_roads.csv")
    print("unlabelled-road zones copied")
ext_root = None
if EXT:
    hits = [h for h in glob.glob(f"{INPUT}/**/Train_style.csv", recursive=True) if EXT_SLUG in h]
    if not hits:
        for archive in [a for a in glob.glob(f"{INPUT}/**/*.zip", recursive=True) if EXT_SLUG in a]:
            print("extracting", archive)
            zipfile.ZipFile(archive).extractall(f"{TEMP}/ext")
        hits = glob.glob(f"{TEMP}/ext/**/Train_style.csv", recursive=True)
    if not hits:
        raise SystemExit(f"external tiles not found under {INPUT} (dataset {EXT_SLUG}-v1)")
    ext_root = os.path.dirname(hits[0])
    if not os.path.lexists(f"{hd}/external/_merged"):
        os.symlink(ext_root, f"{hd}/external/_merged")
    print(len(glob.glob(f"{ext_root}/images/*.png")), "external tiles at", ext_root)

# decode every tile once (hotroad.io reads the packs instead of PNGs: 2-3x faster data loading on 4 CPUs)
packs = []
for img_dir, pack in ((f"{data}/images", f"{TEMP}/images_pack"), (f"{ext_root}/images" if ext_root else None, f"{TEMP}/ext_pack")):
    if img_dir and not DRY and subprocess.run([sys.executable, f"{code}/tools/pack_images.py", "--img-dir", img_dir, "--out", pack,
                                               "--workers", "4"]).returncode == 0:
        packs.append(pack)
if packs:
    os.environ["HOTROAD_IMAGE_PACK"] = os.pathsep.join(packs)

def run(args):
    print("+", " ".join(args), flush=True)
    return 0 if DRY else subprocess.run(args).returncode

folds = f"{code}/folds_spatial.csv"
layout = f"{code}/layout.csv"
aligned = f"{code}/Train_aligned.csv"
failed = []
for job in JOBS:
    cfg, fold, epochs = job[:3]
    mode = job[3] if len(job) > 3 else ""
    lean = mode in ("lean", "val", "final")             # no plain TTA caches; context caches instead (val: validation fold only)
    name = f"{os.path.basename(cfg).split('.')[0]}_f{fold}"
    out = f"{WORK}/runs/{name}"
    t0 = time.time()
    text = open(f"{code}/configs/{cfg}").read()
    lab = next((n for n in LABEL_FILES if n in text), None)
    extra = ["--train-labels", f"{code}/{lab}"] if "train_labels:" in text and lab else []
    rc = run([sys.executable, f"{code}/tools/train.py", "--cfg", f"{code}/configs/{cfg}", "--data-dir", data,
              "--folds", folds, "--layout", layout, "--fold", str(fold), "--out", out, "--epochs", str(epochs),
              "--workers", "4"] + extra)
    ckpt = f"{out}/best.pt" if os.path.exists(f"{out}/best.pt") else f"{out}/last.pt"   # fold -1 (all data): no validation, last.pt only
    if rc == 0 and lean:
        todo = [("Train.csv", "val_ctx_best", ["--folds", folds, "--fold", str(fold)])] if fold >= 0 else []
        if mode == "lean" or fold < 0:
            todo.append(("Test.csv", "test_ctx_best", []))
        win = (["--window", "1", "--stride", "64", "--keep", "64", "--tta", "flip", "--batch-size", "32"]
               if ("vit_" in text and "size: 512" not in text) else
               ["--window", "2", "--keep", "64", "--tta", "flip", "--batch-size", "8"])   # plain ViTs: 256-px windows (as pod/w5_job.sh)
        for csv_name, tag, sel in todo:
            rc = rc or run([sys.executable, f"{code}/tools/infer_stitch.py", "--ckpt", ckpt, "--data-dir", data,
                            "--csv", csv_name, "--layout", layout] + sel + win + ["--out", f"{out}/{tag}.npz"])
    if rc == 0 and mode == "final":                                   # tile-only test probabilities for the non-context submission
        rc = run([sys.executable, f"{code}/tools/infer.py", "--ckpt", ckpt, "--data-dir", data,
                  "--csv", "Test.csv", "--out", f"{out}/test_probs.npz", "--tta", "d4", "--workers", "4"])
    if rc == 0 and mode == "val" and fold >= 0:                       # leaderboard-style score of the validation fold, in the log
        print(f"SCORE {name} (interior + city mix row is the estimate):", flush=True)
        run([sys.executable, f"{code}/tools/lb_estimate.py", "--probs", f"{out}/val_ctx_best.npz", "--post",
             f"{code}/configs/post_ctx_v4.yaml", "--data-dir", data, "--layout", layout, "--folds", folds,
             "--profile", "lb", "--boot", "20", "--workers", "4"])
    if rc == 0 and not lean and fold >= 0:
        rc = run([sys.executable, f"{code}/tools/infer.py", "--ckpt", ckpt, "--data-dir", data,
                  "--csv", "Train.csv", "--folds", folds, "--fold", str(fold), "--out", f"{out}/val_tta.npz",
                  "--tta", "d4", "--workers", "4"])
    if rc == 0 and not lean:
        rc = run([sys.executable, f"{code}/tools/infer.py", "--ckpt", ckpt, "--data-dir", data,
                  "--csv", "Test.csv", "--out", f"{out}/test_probs.npz", "--tta", "d4", "--workers", "4"])
    if rc == 0 and not lean and fold >= 0:                  # context inference on the validation fold (training tiles only)
        for tag in ("best", "last"):
            if os.path.exists(f"{out}/{tag}.pt"):
                run([sys.executable, f"{code}/tools/infer_stitch.py", "--ckpt", f"{out}/{tag}.pt", "--data-dir", data,
                     "--layout", layout, "--folds", folds, "--fold", str(fold), "--window", "2", "--keep", "64",
                     "--tta", "flip", "--batch-size", "8", "--out", f"{out}/val_ctx_{tag}.npz"])
    print(f"=== {name}: {'ok' if rc == 0 else 'FAILED'} in {(time.time() - t0) / 60:.1f} min", flush=True)
    if rc != 0:
        failed.append(name)
shutil.rmtree(code, ignore_errors=True)
if failed:
    raise SystemExit(f"failed jobs: {failed}")
'''


def bundle(texts=()) -> str:
    """The code, the fold and layout tables and - only when a job's config names them - the refined label files.
    (Kaggle refuses a script kernel of a few megabytes; the aligned labels alone are 4 MB.)"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for folder in ("hotroad", "tools", "configs"):
            for path in sorted((ROOT / folder).rglob("*")):
                if path.is_file() and "__pycache__" not in path.parts:
                    zf.write(path, path.relative_to(ROOT).as_posix())
        zf.write(DATA / "zindi" / "folds_spatial.csv", "folds_spatial.csv")
        zf.write(DATA / "eda" / "layout.csv", "layout.csv")
        for extra_csv in LABEL_FILES + ("Test_pseudo.csv", "Train_unlabelled_roads.csv"):
            if (DATA / "zindi" / extra_csv).is_file() and any(extra_csv in t for t in texts):
                zf.write(DATA / "zindi" / extra_csv, extra_csv)
    return base64.b64encode(buf.getvalue()).decode()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--jobs", nargs="+", required=True, help="CONFIG:FOLD:EPOCHS[:lean|val|final]")
    ap.add_argument("--out")
    args = ap.parse_args()
    jobs = []
    for job in args.jobs:
        parts = job.split(":")
        cfg, fold, epochs = parts[:3]
        if not (ROOT / "configs" / cfg).is_file():
            raise SystemExit(f"no such config: {cfg}")
        jobs.append((cfg, int(fold), int(epochs)) + tuple(parts[3:4]))
    out = Path(args.out) if args.out else DATA / "kaggle" / "kernels" / args.slug
    out.mkdir(parents=True, exist_ok=True)
    texts = [(ROOT / "configs" / j[0]).read_text() for j in jobs]
    code = bundle(texts)
    ext = any("external/_merged" in t for t in texts)
    script = f'CODE_B64 = "{code}"\n' + RUNNER.replace("__JOBS__", repr(jobs)).replace("__EXT__", repr(ext))
    (out / "run.py").write_text(script, encoding="utf-8")
    meta = {"id": f"{OWNER}/{args.slug}", "title": args.slug, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [DATASET] + ([DATASET_EXT] if ext else []), "competition_sources": [], "kernel_sources": []}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{out}: run.py {len(script) / 1024:.0f} KB, jobs {jobs}, external tiles {'on' if ext else 'off'}")


if __name__ == "__main__":
    main()
