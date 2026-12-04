"""Build a Kaggle script kernel that computes SAM 3 text-prompted road maps for competition tiles.

    python kaggle/build_sam3_kernel.py --slug hotroad-sam3-probe --folds 0            # validation fold 0 only
    python kaggle/build_sam3_kernel.py --slug hotroad-sam3-all --folds 0 1 2 3 4 --test

SAM 3 needs CUDA, so it runs on Kaggle. The model code (from the earlier 주제3 package) travels inside the
script; the weights come from the private dataset hongtaeyang/hotosm-sam3-assets. For every tile and every
prompt the kernel stores the "concept map" used in that package: max(semantic head, instance masks x scores)
x presence, resampled to the 256-px tile. Output: sam3/<part>.npz with ids, prompts, maps (N, P, 256, 256) uint8.

Licence note: SAM 3 is distributed under Meta's "SAM License" and its weights are gated on Hugging Face.
Whether that counts as "openly available to everyone" for this competition has not been confirmed
(the same question about DINOv3 is unanswered on the forum) - see docs/STATUS.md before submitting anything
that depends on these maps.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_kernel import DATA, DATASET, OWNER  # noqa: E402

SAM3_SRC = Path.home() / "Desktop" / "대회" / "주제3" / "teammate_y_0930" / "pkg_v2" / "assets" / "sam3"
SAM3_DATASET = f"{OWNER}/hotosm-sam3-assets"

RUNNER = r'''
import base64, csv, glob, io, os, subprocess, sys, time, zipfile
import numpy as np

PROMPTS = __PROMPTS__
FOLDS = __FOLDS__
TEST = __TEST__
LIMIT = int(os.environ.get("HOTROAD_LIMIT", "0"))
INPUT = "/kaggle/input"
WORK = "/kaggle/working"

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ftfy", "iopath", "regex"], check=False)
code = f"{WORK}/sam3code"
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE_B64))).extractall(code)
sys.path.insert(0, code)

def find(name):
    hits = glob.glob(f"{INPUT}/**/{name}", recursive=True)
    if not hits:
        raise SystemExit(f"{name} not found under {INPUT}")
    return hits[0]

weights, vocab = find("sam3_detector_fp16.pt"), find("bpe_simple_vocab_16e6.txt.gz")
images = {os.path.basename(p)[:-4]: p for p in glob.glob(f"{INPUT}/**/images/*.png", recursive=True)}
print(len(images), "images found;", weights, flush=True)
fold_of = {r["ID"]: int(r["fold"]) for r in csv.DictReader(open(f"{code}/folds_spatial.csv", encoding="utf-8-sig"))}
test_ids = [r["ID"] for r in csv.DictReader(open(find("Test.csv"), encoding="utf-8-sig"))]

import torch
import torch.nn.functional as F
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

device = "cuda"
model = build_sam3_image_model(bpe_path=vocab, checkpoint_path=weights, load_from_HF=False, device=device).eval()
proc = Sam3Processor(model, device=device, confidence_threshold=0.0)

@torch.inference_mode()
def concept_maps(path):
    state = proc.set_image(Image.open(path).convert("RGB"))
    state["geometric_prompt"] = model._get_dummy_prompt()
    out_maps = []
    for prompt in PROMPTS:
        state["backbone_out"].update(model.backbone.forward_text([prompt], device=device))
        out = model.forward_grounding(backbone_out=state["backbone_out"], find_input=proc.find_stage,
                                      geometric_prompt=state["geometric_prompt"], find_target=None)
        semantic = out["semantic_seg"].float().sigmoid()
        instance = (out["pred_masks"].float().sigmoid() *
                    out["pred_logits"].float().sigmoid().flatten(1)[:, :, None, None]).amax(1, keepdim=True)
        presence = out["presence_logit_dec"].float().sigmoid().reshape(1, 1, 1, 1)
        merged = torch.maximum(semantic, F.interpolate(instance, semantic.shape[-2:], mode="bilinear", align_corners=False)
                               if instance.shape[-2:] != semantic.shape[-2:] else instance) * presence
        out_maps.append(F.interpolate(merged, (256, 256), mode="bilinear", align_corners=False)[0, 0])
    return torch.stack(out_maps).clamp(0, 1).mul(255).round().to(torch.uint8).cpu().numpy()

os.makedirs(f"{WORK}/sam3", exist_ok=True)
parts = [(f"train_f{k}", sorted(t for t, f in fold_of.items() if f == k)) for k in FOLDS]
if TEST:
    parts.append(("test", sorted(test_ids)))
for name, ids in parts:
    if LIMIT:
        ids = ids[:LIMIT]
    t0 = time.time()
    maps = np.zeros((len(ids), len(PROMPTS), 256, 256), dtype=np.uint8)
    for k, t in enumerate(ids):
        maps[k] = concept_maps(images[t])
        if k in (0, 9, 99) or (k + 1) % 500 == 0:
            print(f"{name}: {k + 1}/{len(ids)} tiles, {(time.time() - t0) / (k + 1):.2f} s per tile", flush=True)
    np.savez_compressed(f"{WORK}/sam3/{name}.npz", ids=np.array(ids), prompts=np.array(PROMPTS), maps=maps)
    print(f"=== {name}: {len(ids)} tiles in {(time.time() - t0) / 60:.1f} min", flush=True)
import shutil
shutil.rmtree(code, ignore_errors=True)
'''


def bundle() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(SAM3_SRC.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                zf.write(path, (Path("sam3") / path.relative_to(SAM3_SRC)).as_posix())
        zf.write(DATA / "zindi" / "folds_spatial.csv", "folds_spatial.csv")
    return base64.b64encode(buf.getvalue()).decode()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--folds", nargs="*", type=int, default=[0])
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--prompts", nargs="+", default=["road", "street", "path", "dirt road", "footpath", "track"])
    args = ap.parse_args()
    out = DATA / "kaggle" / "kernels" / args.slug
    out.mkdir(parents=True, exist_ok=True)
    script = (f'CODE_B64 = "{bundle()}"\n' + RUNNER.replace("__PROMPTS__", repr(list(args.prompts)))
              .replace("__FOLDS__", repr(list(args.folds))).replace("__TEST__", repr(bool(args.test))))
    (out / "run.py").write_text(script, encoding="utf-8")
    meta = {"id": f"{OWNER}/{args.slug}", "title": args.slug, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [DATASET, SAM3_DATASET], "competition_sources": [], "kernel_sources": []}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{out}: run.py {len(script) / 1024:.0f} KB, folds {args.folds}, test {args.test}, prompts {args.prompts}")


if __name__ == "__main__":
    main()
