# Paste into one Kaggle notebook cell (GPU on, Internet on, both datasets attached).
import glob, os, shutil, subprocess, sys

FOLDS = [0]                      # which spatial folds to train in this session
CFG = "r1_cnxt.yaml"             # a file from configs/
EPOCHS = 30

code = glob.glob("/kaggle/input/**/hotroad_code", recursive=True)[0]
work = "/kaggle/working/hotroad_code"
shutil.copytree(code, work, dirs_exist_ok=True)
train_csv = glob.glob("/kaggle/input/**/Train.csv", recursive=True)[0]
test_csv = glob.glob("/kaggle/input/**/Test.csv", recursive=True)[0]

# the pipeline expects one folder with Train.csv, Test.csv, SampleSubmission.csv and images/
data = "/kaggle/working/zindi"
os.makedirs(f"{data}/images", exist_ok=True)
for src in (os.path.dirname(train_csv), os.path.dirname(test_csv)):
    for name in os.listdir(src):
        if name.endswith(".csv") and not os.path.exists(f"{data}/{name}"):
            shutil.copy(f"{src}/{name}", f"{data}/{name}")
    for png in glob.glob(f"{src}/images/*.png"):
        dst = f"{data}/images/{os.path.basename(png)}"
        if not os.path.exists(dst):
            os.symlink(png, dst)
print(len(os.listdir(f"{data}/images")), "images linked")

for fold in FOLDS:
    out = f"/kaggle/working/runs/{CFG.split('.')[0]}_f{fold}"
    subprocess.run([sys.executable, f"{work}/tools/train.py", "--cfg", f"{work}/configs/{CFG}", "--data-dir", data,
                    "--folds", f"{work}/folds_spatial.csv", "--fold", str(fold), "--out", out,
                    "--epochs", str(EPOCHS), "--workers", "4"], check=True)
    subprocess.run([sys.executable, f"{work}/tools/infer.py", "--ckpt", f"{out}/best.pt", "--data-dir", data,
                    "--csv", "Test.csv", "--out", f"{out}/test_probs.npz", "--tta", "d4"], check=True)
