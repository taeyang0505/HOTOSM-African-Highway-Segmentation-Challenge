#!/usr/bin/env python3
"""Run a list of training jobs on the GPUs of one machine (RunPod pod), one job per GPU slot.

    python pod/queue.py pod/wave1.yaml                      # all jobs, every GPU, in the listed order
    python pod/queue.py pod/wave1.yaml --dry-run            # print every command, start nothing
    python pod/queue.py pod/wave1.yaml --only base,ctx512   # a subset (still in the listed order)
    python pod/queue.py pod/wave1.yaml --per-gpu 2          # two light jobs share a GPU (heavy ones get one alone)
    python pod/queue.py --status                            # what is running / done (reads runs/pod_status.json)

Folders (override with --root / --code / --data / --runs):
    /workspace/hotosm/code   hotroad/, tools/, configs/, pod/        (pod/sync.sh puts them there)
    /workspace/hotosm/data   zindi/{Train.csv,Test.csv,folds_spatial.csv,Train_aligned.csv,images/}, eda/layout.csv
    /workspace/hotosm/runs   one folder per job, pod_results.jsonl, pod_results.md, pod_status.json

One job = the steps the Kaggle kernel (kaggle/build_kernel.py) runs, plus scoring:
    train     tools/train.py with the job's config; data / fold / output paths given on the command line
    val_tta   tools/infer.py on the validation fold, 8-view TTA, for best.pt (and last.pt)      -> val_tta*.npz
    ctx       tools/infer_stitch.py on the validation fold (window 2, keep 64, flip TTA)         -> val_ctx_*.npz
    presence  tools/add_presence.py: tile-presence of the plain cache into the context cache     -> val_ctxp_*.npz
    score     tools/lb_estimate.py --profile lb lb4px: context caches with configs/post_ctx_v2.yaml,
              the plain cache with configs/post_v2.yaml; the "interior + city mix" row is the result
The first three need the GPU; it is handed to the next job as soon as they are done.

Restartable: every finished step leaves `.pod_done_<step>` in the run folder and is skipped next time. A run
whose training did not finish is moved aside (`<run>.partial-<time>`) and trained again from the start
(the trainer cannot resume mid-run). A failed job is recorded and the queue goes on.
The code is copied to <root>/snapshots/<time>/ first and every job runs from that copy, so syncing new
code while the queue is running cannot mix versions (same idea as tools/run_frozen.sh).

Only the standard library and PyYAML are used here.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import yaml

STEPS = ("train", "val_tta", "ctx", "presence", "score")
GPU_STEPS = ("train", "val_tta", "ctx")
PROFILES = ("lb", "lb4px")
THREAD_ENV = {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "NUMEXPR_NUM_THREADS": "2",
              "OPENCV_FOR_THREADS_NUM": "1", "PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"}

# stand-in for a step in --fake mode: sleeps, creates the files the real step would, prints a score table
FAKE = r'''
import json, sys, time, zlib
step, seconds, fail, name = sys.argv[1], float(sys.argv[2]), sys.argv[3] == "1", sys.argv[4]
outs = sys.argv[5:]
time.sleep(seconds)
if fail:
    print("fake failure in", step); sys.exit(3)
for o in outs:
    if o.endswith("best_val.json"):
        open(o, "w").write(json.dumps({"epoch": 2 if "bestlast" in name else 1, "score": 0.47}))
    elif o.endswith("log.jsonl"):
        open(o, "w").write("\n".join(json.dumps({"epoch": e, "seconds": 1.0}) for e in range(3)) + "\n")
    else:
        open(o, "a").close()
if step == "score":
    s = 0.55 + (zlib.crc32(name.encode()) % 1000) / 20000.0
    for prof in ("lb", "lb4px"):
        print(f"\n### scorer profile: {prof}\n")
        print("| tiles used | n | score | line F1 (P/R) | APLS (tiles) | TOPO (P/R) |\n|---|---|---|---|---|---|")
        print(f"| all | 1450 | {s - 0.01:.4f} | 0.5700 (0.600/0.550) | 0.5900 (1100) | 0.6000 (0.800/0.480) |")
        print(f"| **interior + city mix** | 1025 | {s:.4f} | 0.5800 (0.610/0.560) | 0.6100 (800) | 0.6050 (0.805/0.485) |")
print("fake", step, "done")
'''

ROW = re.compile(r"^\|\s*(?P<name>[^|]+?)\s*\|\s*(?P<n>\d+)\s*\|\s*(?P<score>[\d.]+)\s*\|\s*(?P<f1>[\d.]+)\s*\((?P<p>[\d.]+)/(?P<r>[\d.]+)\)"
                 r"\s*\|\s*(?P<apls>[\d.]+)\s*\((?P<apls_tiles>\d+)\)\s*\|\s*(?P<topo>[\d.]+)\s*\((?P<topo_p>[\d.]+)/(?P<topo_r>[\d.]+)\)\s*\|")


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def say(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------
# machine
# ----------------------------------------------------------------------------
def detect_gpus(arg: str) -> List[str]:
    if arg and arg != "all":
        return [g.strip() for g in arg.split(",") if g.strip()]
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in out.strip().splitlines():
        gpus.append(line.split(",")[0].strip())
        say(f"GPU {line.strip()}")
    return gpus


def cpu_budget() -> int:
    """CPUs this container may really use: the affinity mask and the cgroup quota, not the host's core count."""
    n = os.cpu_count() or 1
    try:
        n = min(n, len(os.sched_getaffinity(0)))
    except AttributeError:                                    # macOS
        pass
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max":
            n = min(n, max(1, int(int(quota) / int(period))))
    except (OSError, ValueError):
        try:
            quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
            period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
            if quota > 0:
                n = min(n, max(1, quota // period))
        except (OSError, ValueError):
            pass
    return n


def clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


# ----------------------------------------------------------------------------
# jobs
# ----------------------------------------------------------------------------
class Job:
    def __init__(self, spec: dict, defaults: dict, prefix: str, ctx: "Ctx"):
        s = {**defaults, **spec}
        self.spec = s
        self.code = ctx.code                                   # the code snapshot this job runs from
        self.name = str(s["name"])
        self.cfg_rel = str(s["cfg"])
        self.fold = int(s.get("fold", 0))
        self.run_name = f"{prefix}{self.name}_f{self.fold}"
        self.run = ctx.runs / self.run_name
        self.heavy = bool(s.get("heavy", False))
        self.windows = [int(w) for w in s.get("ctx_windows", [2])]
        self.epochs = s.get("epochs")
        self.batch_size = s.get("batch_size")
        self.retry_batch_size = s.get("retry_batch_size")
        self.tta = str(s.get("tta", "d4"))
        self.ctx_tta = str(s.get("ctx_tta", "flip"))
        self.keep = int(s.get("ctx_keep", 64))
        self.est_min = float(s.get("est_min", 0) or 0)
        self.note = str(s.get("note", "") or "")
        self.dup = str(s.get("dup_kaggle", "") or "")
        self.skip = bool(s.get("skip", False))
        # runtime state
        self.gpu: Optional[str] = None
        self.gpu_used: Optional[str] = None
        self.step: Optional[str] = None
        self.cmds: List[dict] = []
        self.proc: Optional[subprocess.Popen] = None
        self.sink = None
        self.t_step = 0.0
        self.t_job = 0.0
        self.minutes: Dict[str, float] = {}
        self.status = "pending"
        self.failed_step: Optional[str] = None
        self.retried = False

    # --- files ------------------------------------------------------------
    def marker(self, step: str) -> Path:
        return self.run / f".pod_done_{step}"

    def done(self, step: str) -> bool:
        return self.marker(step).is_file()

    def next_step(self) -> Optional[str]:
        for step in STEPS:
            if not self.done(step):
                return step
        return None

    @property
    def log(self) -> Path:
        return self.run / "console.log"

    def epochs_seen(self):
        """(best epoch, last epoch) from the trainer's files, or (None, None)."""
        best = last = None
        try:
            best = int(json.loads((self.run / "best_val.json").read_text())["epoch"])
        except (OSError, ValueError, KeyError):
            pass
        try:
            lines = [ln for ln in (self.run / "log.jsonl").read_text().splitlines() if ln.strip()]
            last = int(json.loads(lines[-1])["epoch"])
        except (OSError, ValueError, KeyError, IndexError):
            pass
        return best, last

    def tags(self, assume_both: bool = False) -> List[str]:
        """Checkpoints to evaluate: best.pt, and last.pt when it is a different epoch."""
        if assume_both:
            return ["best", "last"]
        best, last = self.epochs_seen()
        out = ["best"] if (self.run / "best.pt").exists() else []
        if (self.run / "last.pt").exists() and not (out and best is not None and best == last):
            out.append("last")
        return out

    @staticmethod
    def suffix(window: int) -> str:
        return "" if window == 2 else f"_w{window}"


class Ctx:
    """Paths and per-job resources shared by all command builders."""

    def __init__(self, args, code: Path):
        self.args = args
        self.code = code
        self.data = Path(args.data)
        self.runs = Path(args.runs)
        self.py = args.python or sys.executable
        self.train_workers = 8
        self.score_workers = 8

    # every builder returns a list of {"argv": [...], "stdout": path or None, "outs": [files the step creates]}
    @staticmethod
    def tool(job: "Job", name: str) -> str:
        return str(job.code / "tools" / name)

    def zindi(self) -> str:
        return str(self.data / "zindi")

    def folds(self) -> str:
        return str(self.data / "zindi" / "folds_spatial.csv")

    def layout(self) -> str:
        return str(self.data / "eda" / "layout.csv")

    def train(self, job: Job, batch_size=None) -> List[dict]:
        cfg_path = job.code / job.cfg_rel
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        argv = [self.py, self.tool(job, "train.py"), "--cfg", str(cfg_path), "--data-dir", self.zindi(), "--folds", self.folds(),
                "--layout", self.layout(), "--fold", str(job.fold), "--out", str(job.run), "--workers", str(self.train_workers)]
        labels = (cfg.get("data") or {}).get("train_labels")
        if labels:                                            # refined training labels: same file name inside the pod's data folder
            argv += ["--train-labels", str(self.data / "zindi" / Path(str(labels)).name)]
        if job.epochs:
            argv += ["--epochs", str(int(job.epochs))]
        size = batch_size or job.batch_size
        if size:
            argv += ["--batch-size", str(int(size))]
        argv += [str(a) for a in job.spec.get("train_args", [])]
        r = job.run
        return [{"argv": argv, "stdout": None,
                 "outs": [str(r / f) for f in ("config.yaml", "log.jsonl", "best_val.json", "best.pt", "last.pt", "val_probs.npz")]}]

    def val_tta(self, job: Job, tags: List[str]) -> List[dict]:
        out = []
        for tag in tags:
            dst = job.run / ("val_tta.npz" if tag == "best" else f"val_tta_{tag}.npz")
            out.append({"argv": [self.py, self.tool(job, "infer.py"), "--ckpt", str(job.run / f"{tag}.pt"), "--data-dir", self.zindi(),
                                 "--csv", "Train.csv", "--folds", self.folds(), "--fold", str(job.fold), "--out", str(dst),
                                 "--tta", job.tta, "--workers", str(min(4, self.train_workers))],
                        "stdout": None, "outs": [str(dst)]})
        return out

    def ctx(self, job: Job, tags: List[str]) -> List[dict]:
        out = []
        for window in job.windows:
            for tag in tags:
                dst = job.run / f"val_ctx_{tag}{job.suffix(window)}.npz"
                out.append({"argv": [self.py, self.tool(job, "infer_stitch.py"), "--ckpt", str(job.run / f"{tag}.pt"),
                                     "--data-dir", self.zindi(), "--layout", self.layout(), "--folds", self.folds(),
                                     "--fold", str(job.fold), "--window", str(window), "--keep", str(job.keep),
                                     "--tta", job.ctx_tta, "--batch-size", str(8 if window <= 2 else 4), "--out", str(dst)],
                            "stdout": None, "outs": [str(dst)]})
        return out

    def presence(self, job: Job, tags: List[str]) -> List[dict]:
        out = []
        for window in job.windows:
            for tag in tags:
                plain = job.run / ("val_tta.npz" if tag == "best" else f"val_tta_{tag}.npz")
                dst = job.run / f"val_ctxp_{tag}{job.suffix(window)}.npz"
                out.append({"argv": [self.py, self.tool(job, "add_presence.py"), "--ctx", str(job.run / f"val_ctx_{tag}{job.suffix(window)}.npz"),
                                     "--plain", str(plain), "--out", str(dst)], "stdout": None, "outs": [str(dst)]})
        return out

    def score_keys(self, job: Job, tags: List[str]) -> List[tuple]:
        """(key, cache file, post config) for every scored cache."""
        keys = [(f"ctx_{tag}{job.suffix(w)}", job.run / f"val_ctxp_{tag}{job.suffix(w)}.npz", "post_ctx_v2.yaml")
                for w in job.windows for tag in tags]
        if "best" in tags:
            keys.append(("tile_best", job.run / "val_tta.npz", "post_v2.yaml"))
        return keys

    def score(self, job: Job, tags: List[str]) -> List[dict]:
        out = []
        for key, cache, post in self.score_keys(job, tags):
            dst = job.run / f"score_{key}.txt"
            out.append({"argv": [self.py, self.tool(job, "lb_estimate.py"), "--probs", str(cache), "--post", str(job.code / "configs" / post),
                                 "--data-dir", self.zindi(), "--layout", self.layout(), "--folds", self.folds(),
                                 "--profile", *PROFILES, "--workers", str(self.score_workers)],
                        "stdout": str(dst), "outs": [str(dst)]})
        return out

    def build(self, job: Job, step: str, assume_both: bool = False, batch_size=None) -> List[dict]:
        if step == "train":
            return self.train(job, batch_size)
        tags = job.tags(assume_both)
        return getattr(self, step)(job, tags)


def parse_scores(text: str) -> Dict[str, dict]:
    """{profile: {"est": row, "all": row}} from tools/lb_estimate.py output."""
    out: Dict[str, dict] = {}
    profile = None
    for line in text.splitlines():
        if line.startswith("### scorer profile:"):
            profile = line.split(":", 1)[1].strip()
            out[profile] = {}
            continue
        m = ROW.match(line.strip())
        if not m or profile is None:
            continue
        name = m.group("name").strip("* ").lower()
        row = {k: (int(v) if k in ("n", "apls_tiles") else float(v)) for k, v in m.groupdict().items() if k != "name"}
        if name == "interior + city mix":
            out[profile]["est"] = row
        elif name == "all":
            out[profile]["all"] = row
    return out


def collect(job: Job, ctx: Ctx) -> dict:
    """Everything known about a job from its files (used for the results line)."""
    best, last = job.epochs_seen()
    proxy = None
    try:
        proxy = float(json.loads((job.run / "best_val.json").read_text())["score"])
    except (OSError, ValueError, KeyError):
        pass
    scores = {}
    for path in sorted(job.run.glob("score_*.txt")):
        parsed = parse_scores(path.read_text(encoding="utf-8", errors="replace"))
        if parsed:
            scores[path.stem[len("score_"):]] = parsed
    main = None
    for key, parsed in scores.items():
        est = (parsed.get("lb") or {}).get("est")
        if key.startswith("ctx_") and est and (main is None or est["score"] > main["score"]):
            main = {"key": key, **est}
    return {"best_epoch": best, "last_epoch": last, "proxy_best": proxy, "scores": scores, "main": main}


def write_results_md(ctx: Ctx) -> None:
    path = ctx.runs / "pod_results.jsonl"
    latest: Dict[str, dict] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            latest[rec["run"]] = rec                           # the last line of a run wins

    def est(rec, key, profile="lb"):
        return (((rec.get("scores") or {}).get(key) or {}).get(profile) or {}).get("est")

    def fmt(e):
        return "–" if not e else f"{e['score']:.4f}"

    ok = sorted((r for r in latest.values() if r.get("status") == "ok" and r.get("main")), key=lambda r: -r["main"]["score"])
    rest = [r for r in latest.values() if r not in ok]
    lines = [f"# Pod results ({now()}, host {socket.gethostname()})", "",
             "Scores are tools/lb_estimate.py's \"interior + city mix\" row on the job's validation fold, scorer profile `lb`",
             "(every tile taken as 0.25 m/px). ctx = context inference (window 2, keep 64, flip TTA) + configs/post_ctx_v2.yaml;",
             "tile = single-tile 8-view TTA + configs/post_v2.yaml. Sorted by the better of the best.pt / last.pt context score.", "",
             "| # | job | ctx `lb` | from | line F1 (P/R) | APLS | TOPO (P/R) | ctx best.pt | ctx last.pt | tile best.pt | ctx `lb4px` | proxy best @ep | train min | total min | note |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(ok, 1):
        m = r["main"]
        proxy = "–" if r.get("proxy_best") is None else f"{r['proxy_best']:.4f} @{r.get('best_epoch')}"
        mins = r.get("minutes") or {}
        lines.append(f"| {i} | {r['name']} | **{m['score']:.4f}** | {m['key']} | {m['f1']:.3f} ({m['p']:.3f}/{m['r']:.3f}) | {m['apls']:.3f} | "
                     f"{m['topo']:.3f} ({m['topo_p']:.3f}/{m['topo_r']:.3f}) | {fmt(est(r, 'ctx_best'))} | {fmt(est(r, 'ctx_last'))} | "
                     f"{fmt(est(r, 'tile_best'))} | {fmt(est(r, m['key'], 'lb4px'))} | {proxy} | {mins.get('train', 0):.0f} | {mins.get('total', 0):.0f} | "
                     f"{r.get('note', '')} |")
    if rest:
        lines += ["", "## Not finished", "", "| job | status | step | log |", "|---|---|---|---|"]
        for r in rest:
            lines.append(f"| {r['name']} | {r.get('status')} | {r.get('failed_step') or ''} | {r.get('log', '')} |")
    tmp = ctx.runs / "pod_results.md.tmp"
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(ctx.runs / "pod_results.md")


def record(job: Job, ctx: Ctx) -> None:
    rec = {"name": job.name, "run": job.run_name, "cfg": job.cfg_rel, "fold": job.fold, "status": job.status,
           "failed_step": job.failed_step, "gpu": job.gpu_used, "minutes": {k: round(v, 1) for k, v in job.minutes.items()},
           "note": job.note, "dup_kaggle": job.dup, "finished": now(), "host": socket.gethostname(), "code": str(job.code),
           "log": str(job.log), **collect(job, ctx)}
    with (ctx.runs / "pod_results.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    write_results_md(ctx)


# ----------------------------------------------------------------------------
# the queue
# ----------------------------------------------------------------------------
class Queue:
    def __init__(self, jobs: List[Job], ctx: Ctx, gpus: List[str], per_gpu: int, loader=None):
        self.jobs, self.ctx, self.gpus, self.per_gpu = jobs, ctx, gpus, per_gpu
        self.used = {g: 0 for g in gpus}
        self.pending = [j for j in jobs]
        self.running: List[Job] = []
        self.finished: List[Job] = []
        self.skipped: List[str] = []
        self.args = ctx.args
        self.stop = False
        self.loader = loader                                   # callable(known names) -> new Job objects from the job file
        self.t_reload = time.time()

    # --- changes while running -----------------------------------------------
    def live_changes(self) -> None:
        """runs/pod_skip.txt: names of pending jobs to drop. The job file: jobs appended to it are picked up."""
        skip_file = self.ctx.runs / "pod_skip.txt"
        if skip_file.is_file():
            names = {ln.strip() for ln in skip_file.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")}
            for job in [j for j in self.pending if j.name in names]:
                self.pending.remove(job)
                self.skipped.append(job.name)
                say(f"{job.name}: skipped (listed in {skip_file.name})")
        if self.loader and self.args.reload > 0 and time.time() - self.t_reload >= self.args.reload:
            self.t_reload = time.time()
            try:
                new = self.loader({j.name for j in self.jobs} | set(self.skipped))
            except Exception as exc:                           # a half-written job file must not stop the queue
                say(f"job file not re-read: {exc}")
                new = []
            for job in new:
                self.jobs.append(job)
                self.pending.append(job)
                say(f"{job.name}: added from the job file (code {job.code})")

    # --- GPU slots --------------------------------------------------------
    def need(self, job: Job) -> int:
        return self.per_gpu if job.heavy else 1

    def take(self, job: Job, blocked: Optional[str]) -> bool:
        need = self.need(job)
        order = sorted(self.gpus, key=lambda g: (self.used[g], self.gpus.index(g)))
        for g in order:
            if g != blocked and self.used[g] + need <= self.per_gpu:
                self.used[g] += need
                job.gpu = job.gpu_used = g
                return True
        return False

    def release(self, job: Job) -> None:
        if job.gpu is not None:
            self.used[job.gpu] -= self.need(job)
            job.gpu = None

    # --- steps ------------------------------------------------------------
    def env(self, job: Job) -> dict:
        return {**os.environ, **THREAD_ENV, "CUDA_VISIBLE_DEVICES": job.gpu if job.gpu is not None else ""}

    def start_step(self, job: Job, step: str, batch_size=None) -> None:
        job.step = step
        job.t_step = time.time()
        if step == "train" and job.run.exists() and any(job.run.iterdir()) and not job.retried:
            aside = job.run.with_name(f"{job.run.name}.partial-{time.strftime('%m%d-%H%M%S')}")
            job.run.rename(aside)
            say(f"{job.name}: unfinished run moved to {aside.name}")
        job.run.mkdir(parents=True, exist_ok=True)
        job.cmds = self.ctx.build(job, step, batch_size=batch_size)
        if not job.cmds:
            raise RuntimeError(f"{job.name}: step {step} has nothing to run (no checkpoint?)")
        say(f"{job.name}: {step} started" + (f" on GPU {job.gpu}" if job.gpu is not None else ""))
        self.launch(job)

    def launch(self, job: Job) -> None:
        cmd = job.cmds[0]
        argv = cmd["argv"]
        if self.args.fake:
            fail = "1" if job.spec.get("fake_fail") == job.step else "0"
            argv = [sys.executable, "-c", FAKE, job.step, str(job.spec.get("fake_seconds", self.args.fake_seconds)), fail,
                    job.name, *cmd["outs"]]
        with job.log.open("a", encoding="utf-8") as fh:
            fh.write(f"\n===== [{now()}] {job.step} | GPU {job.gpu} | " + " ".join(shlex.quote(a) for a in cmd["argv"]) + "\n")
        log = job.log.open("a", encoding="utf-8")
        out = open(cmd["stdout"], "w", encoding="utf-8") if cmd["stdout"] else log
        job.sink = (log, out)
        job.proc = subprocess.Popen(argv, stdout=out, stderr=log, env=self.env(job), start_new_session=True,
                                    cwd=str(job.code))

    def close_sink(self, job: Job) -> None:
        if job.sink:
            for fh in set(job.sink):
                try:
                    fh.close()
                except OSError:
                    pass
        job.sink = None

    def tail(self, job: Job, n: int = 12) -> str:
        try:
            return "\n".join(job.log.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
        except OSError:
            return ""

    def step_finished(self, job: Job, rc: int) -> None:
        cmd = job.cmds[0]
        self.close_sink(job)
        if cmd["stdout"] and Path(cmd["stdout"]).is_file():       # keep the score table in the console log too
            with job.log.open("a", encoding="utf-8") as fh:
                fh.write(Path(cmd["stdout"]).read_text(encoding="utf-8", errors="replace"))
        if rc != 0:
            oom = "out of memory" in self.tail(job, 60).lower()
            if job.step == "train" and oom and job.retry_batch_size and not job.retried:
                job.retried = True
                say(f"{job.name}: out of memory, training again with batch size {job.retry_batch_size}")
                aside = job.run.with_name(f"{job.run.name}.oom-{time.strftime('%m%d-%H%M%S')}")
                job.run.rename(aside)
                self.start_step(job, "train", batch_size=job.retry_batch_size)
                return
            job.minutes[job.step] = job.minutes.get(job.step, 0.0) + (time.time() - job.t_step) / 60
            self.finish(job, "failed", job.step)
            say(f"{job.name}: FAILED in {job.step} (exit {rc}); queue continues. Last lines of {job.log}:\n{self.tail(job)}")
            return
        job.cmds.pop(0)
        if job.cmds:                                           # more commands in this step
            self.launch(job)
            return
        job.minutes[job.step] = job.minutes.get(job.step, 0.0) + (time.time() - job.t_step) / 60
        job.marker(job.step).write_text(now() + "\n")
        say(f"{job.name}: {job.step} done in {job.minutes[job.step]:.1f} min")
        nxt = job.next_step()
        if nxt is None:
            self.finish(job, "ok", None)
            return
        if nxt not in GPU_STEPS:
            self.release(job)                                  # scoring needs no GPU: hand it on now
        try:
            self.start_step(job, nxt)
        except Exception as exc:                               # e.g. a checkpoint is missing
            with job.log.open("a", encoding="utf-8") as fh:
                fh.write(f"queue error before {nxt}: {exc}\n")
            self.finish(job, "failed", nxt)
            say(f"{job.name}: FAILED before {nxt}: {exc}")

    def finish(self, job: Job, status: str, failed_step: Optional[str]) -> None:
        self.release(job)
        job.status, job.failed_step, job.proc = status, failed_step, None
        job.minutes["total"] = (time.time() - job.t_job) / 60
        if job in self.running:
            self.running.remove(job)
        self.finished.append(job)
        record(job, self.ctx)
        self.write_status()
        if status == "ok":
            got = collect(job, self.ctx)["main"]
            say(f"{job.name}: finished in {job.minutes['total']:.1f} min"
                + (f" | context lb {got['score']:.4f} ({got['key']})" if got else " | no score parsed"))

    # --- main loop --------------------------------------------------------
    def write_status(self) -> None:
        status = {"time": now(), "host": socket.gethostname(), "gpus": self.gpus, "per_gpu": self.per_gpu,
                  "running": [{"name": j.name, "step": j.step, "gpu": j.gpu, "step_min": round((time.time() - j.t_step) / 60, 1),
                               "job_min": round((time.time() - j.t_job) / 60, 1), "est_min": j.est_min} for j in self.running],
                  "pending": [j.name for j in self.pending], "skipped": self.skipped,
                  "done": [j.name for j in self.finished if j.status == "ok"],
                  "failed": [{"name": j.name, "step": j.failed_step} for j in self.finished if j.status == "failed"]}
        tmp = self.ctx.runs / "pod_status.json.tmp"
        tmp.write_text(json.dumps(status, indent=1), encoding="utf-8")
        tmp.replace(self.ctx.runs / "pod_status.json")

    def schedule(self) -> None:
        blocked = None                                         # one GPU kept free for a heavy job that is waiting
        for job in list(self.pending):
            if self.args.max_jobs and len(self.running) >= self.args.max_jobs:
                break
            step = job.next_step()
            if step is None:                                   # finished in an earlier run of the queue
                self.pending.remove(job)
                job.status = "ok"
                self.finished.append(job)
                if not self.has_record(job):
                    job.t_job = time.time()
                    record(job, self.ctx)
                say(f"{job.name}: already finished, skipped")
                continue
            if step in GPU_STEPS:
                if not self.gpus:
                    raise SystemExit("no GPU found (nvidia-smi) and none given with --gpus")
                if not self.take(job, blocked):
                    if job.heavy and self.per_gpu > 1 and blocked is None:
                        blocked = min(self.gpus, key=lambda g: self.used[g])
                    continue
            self.pending.remove(job)
            self.running.append(job)
            job.status, job.t_job = "running", time.time()
            try:
                self.start_step(job, step)
                self.write_status()
            except Exception as exc:
                job.run.mkdir(parents=True, exist_ok=True)
                with job.log.open("a", encoding="utf-8") as fh:
                    fh.write(f"queue error before {step}: {exc}\n")
                self.finish(job, "failed", step)
                say(f"{job.name}: FAILED before {step}: {exc}")

    def has_record(self, job: Job) -> bool:
        path = self.ctx.runs / "pod_results.jsonl"
        if not path.is_file():
            return False
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get("run") == job.run_name and rec.get("status") == "ok":
                return True
        return False

    def kill_all(self) -> None:
        for job in self.running:
            if job.proc and job.proc.poll() is None:
                try:
                    os.killpg(job.proc.pid, signal.SIGTERM)
                except (ProcessLookupError, PermissionError):
                    pass
        time.sleep(2)
        for job in self.running:
            if job.proc and job.proc.poll() is None:
                try:
                    os.killpg(job.proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
            self.close_sink(job)

    def run(self) -> int:
        def on_signal(signum, _frame):
            say(f"signal {signum}: stopping the running steps (finished steps keep their markers)")
            self.stop = True
        signal.signal(signal.SIGINT, on_signal)
        signal.signal(signal.SIGTERM, on_signal)
        last_status = 0.0
        while (self.pending or self.running) and not self.stop:
            self.live_changes()
            self.schedule()
            for job in list(self.running):
                rc = job.proc.poll() if job.proc else None
                if rc is not None:
                    self.step_finished(job, rc)
            if time.time() - last_status > 20:
                self.write_status()
                last_status = time.time()
            time.sleep(self.args.poll)
        cut = [f"{j.name}@{j.step}" for j in self.running]
        if self.stop:
            self.kill_all()
        self.write_status()
        write_results_md(self.ctx)
        ok = sum(1 for j in self.finished if j.status == "ok")
        bad = [j.name for j in self.finished if j.status == "failed"]
        say(f"queue {'stopped' if self.stop else 'finished'}: {ok} ok, {len(bad)} failed {bad if bad else ''}, "
            f"{len(cut)} interrupted {cut if cut else ''}, {len(self.pending)} not started | results: {self.ctx.runs / 'pod_results.md'}")
        return 0 if not bad and not self.stop else 1


# ----------------------------------------------------------------------------
# set-up
# ----------------------------------------------------------------------------
def snapshot_code(src: Path, root: Path) -> Path:
    dst = root / "snapshots" / time.strftime("%Y%m%d-%H%M%S")
    k = 1
    while dst.exists():                                        # two snapshots within one second
        k += 1
        dst = dst.with_name(f"{dst.name.split('_')[0]}_{k}")
    for folder in ("hotroad", "tools", "configs", "pod"):
        if (src / folder).is_dir():
            shutil.copytree(src / folder, dst / folder, ignore=shutil.ignore_patterns("__pycache__", ".DS_Store"))
    return dst


def prefetch(jobs: List[Job], ctx: Ctx) -> None:
    """Download every pretrained encoder once, before several jobs ask for the same file at the same moment."""
    names = []
    for job in jobs:
        model = (yaml.safe_load((job.code / job.cfg_rel).read_text(encoding="utf-8")) or {}).get("model") or {}
        name = str(model.get("encoder", "convnext_tiny.fb_in22k_ft_in1k"))
        if model.get("pretrained", True) and name not in names and job.next_step() == "train":
            names.append(name)
    log = ctx.runs / "prefetch.log"
    for name in names:
        say(f"pretrained weights: {name}")
        with log.open("a", encoding="utf-8") as fh:
            rc = subprocess.run([ctx.py, "-c", "import sys, timm; timm.create_model(sys.argv[1], pretrained=True, features_only=True); print('ok', sys.argv[1])",
                                 name], stdout=fh, stderr=fh, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}).returncode
        if rc != 0:
            say(f"WARNING: could not load {name} (see {log}); jobs using it will fail")


def lock(runs: Path, force: bool) -> Path:
    path = runs / ".pod_queue.lock"
    if path.is_file() and not force:
        try:
            pid = int(path.read_text().strip())
            os.kill(pid, 0)                                    # raises if no such process: a stale lock
        except (ValueError, ProcessLookupError):
            pid = 0
        except PermissionError:                                # the process exists but belongs to someone else
            pass
        if pid:
            raise SystemExit(f"another queue (pid {pid}) is using {runs}; stop it first or pass --force-lock")
    path.write_text(str(os.getpid()))
    return path


def show_status(runs: Path) -> None:
    status = runs / "pod_status.json"
    if status.is_file():
        s = json.loads(status.read_text())
        print(f"status at {s['time']} on {s['host']} (GPUs {s['gpus']}, {s['per_gpu']} per GPU)")
        for r in s["running"]:
            print(f"  running  {r['name']:14s} {r['step']:9s} GPU {r['gpu']}  step {r['step_min']} min, job {r['job_min']} min (estimate {r['est_min']:.0f})")
        print(f"  pending  {', '.join(s['pending']) or '-'}")
        print(f"  done     {', '.join(s['done']) or '-'}")
        print(f"  failed   {', '.join(f['name'] + '@' + str(f['step']) for f in s['failed']) or '-'}")
    else:
        print(f"no {status}")
    md = runs / "pod_results.md"
    if md.is_file():
        print()
        print(md.read_text(encoding="utf-8"))


def main() -> int:
    root_default = os.environ.get("POD_ROOT", "/workspace/hotosm")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("jobs", nargs="?", help="job list (YAML), e.g. pod/wave1.yaml")
    ap.add_argument("--root", default=root_default)
    ap.add_argument("--code", help="code folder (default <root>/code)")
    ap.add_argument("--data", help="data folder holding zindi/ and eda/ (default <root>/data)")
    ap.add_argument("--runs", help="output folder (default <root>/runs)")
    ap.add_argument("--python", help="interpreter for the jobs (default: the one running this script)")
    ap.add_argument("--gpus", default="all", help="'all' (nvidia-smi) or a list such as 0,1,3")
    ap.add_argument("--per-gpu", type=int, default=1, help="light jobs per GPU; jobs marked heavy always get a GPU alone")
    ap.add_argument("--max-jobs", type=int, default=0, help="limit on jobs running at once (0 = no limit)")
    ap.add_argument("--cpus", type=int, default=0, help="CPUs to plan with (default: affinity / cgroup quota)")
    ap.add_argument("--workers", type=int, default=0, help="data-loader workers per job (default: CPUs / GPU slots - 1, 2..12)")
    ap.add_argument("--only", default="", help="comma-separated job names")
    ap.add_argument("--skip", default="", help="comma-separated job names to leave out")
    ap.add_argument("--skip-dups", action="store_true", help="leave out jobs marked dup_kaggle")
    ap.add_argument("--dry-run", action="store_true", help="print every command and exit")
    ap.add_argument("--status", action="store_true", help="print pod_status.json and pod_results.md and exit")
    ap.add_argument("--no-snapshot", action="store_true", help="run from the code folder itself")
    ap.add_argument("--no-prefetch", action="store_true")
    ap.add_argument("--force-lock", action="store_true")
    ap.add_argument("--poll", type=float, default=3.0)
    ap.add_argument("--reload", type=float, default=60.0,
                    help="seconds between re-reads of the job file for jobs appended to it (0 = never)")
    ap.add_argument("--fake", action="store_true", help="test the scheduling: steps sleep instead of running the tools")
    ap.add_argument("--fake-seconds", type=float, default=1.0)
    args = ap.parse_args()
    root = Path(args.root).expanduser().resolve()
    args.data = str(Path(args.data).expanduser().resolve()) if args.data else str(root / "data")
    args.runs = str(Path(args.runs).expanduser().resolve()) if args.runs else str(root / "runs")
    code_src = Path(args.code).expanduser().resolve() if args.code else root / "code"
    runs = Path(args.runs)
    if args.status:
        show_status(runs)
        return 0
    if not args.jobs:
        ap.error("a job list is required")

    job_file = Path(args.jobs)
    if not job_file.is_file() and (code_src / args.jobs).is_file():
        job_file = code_src / args.jobs
    job_file = job_file.resolve()
    spec = yaml.safe_load(job_file.read_text(encoding="utf-8"))
    defaults, prefix = spec.get("defaults") or {}, str(spec.get("prefix", ""))

    gpus = detect_gpus(args.gpus)
    cpus = args.cpus or cpu_budget()
    slots = max(1, len(gpus) * max(1, args.per_gpu))
    if args.max_jobs:
        slots = min(slots, args.max_jobs)

    frozen = not (args.dry_run or args.fake or args.no_snapshot)
    if not args.dry_run:
        runs.mkdir(parents=True, exist_ok=True)
    code = snapshot_code(code_src, root) if frozen else code_src
    ctx = Ctx(args, code)
    ctx.train_workers = args.workers or clamp(cpus // slots - 1, 2, 12)
    ctx.score_workers = clamp(cpus // slots, 2, 12)

    only = [n for n in args.only.split(",") if n]
    skip = set(n for n in args.skip.split(",") if n)

    def wanted(j: Job) -> bool:
        return (j.name in only if only else not j.skip) and j.name not in skip and not (args.skip_dups and j.dup)

    jobs = [Job(j, defaults, prefix, ctx) for j in spec["jobs"]]
    names = [j.name for j in jobs]
    if len(set(names)) != len(names):
        raise SystemExit("duplicate job names in the job list")
    unknown = [n for n in only + sorted(skip) if n not in names]
    if unknown:
        raise SystemExit(f"unknown job names: {unknown}; the list has {names}")
    jobs = [j for j in jobs if wanted(j)]
    missing = [j.cfg_rel for j in jobs if not (code / j.cfg_rel).is_file()]
    if missing:
        raise SystemExit(f"configs not found under {code}: {missing}")
    listed = set(names)                                        # every name taken from the job file so far, wanted or not
    warned: set = set()

    def load_new(known: set) -> List[Job]:
        """Jobs appended to the job file since the queue started; they run from a fresh copy of the code."""
        fresh = yaml.safe_load(job_file.read_text(encoding="utf-8")) or {}
        specs = []
        for j in fresh.get("jobs") or []:
            name = str(j.get("name"))
            if name in known or name in listed:
                continue
            if not (code_src / str(j.get("cfg"))).is_file():   # not synced yet: look again at the next re-read
                if name not in warned:
                    warned.add(name)
                    say(f"{name}: config {j.get('cfg')} not found under {code_src}; waiting for it")
                continue
            specs.append(j)
        if not specs:
            return []
        import copy
        ctx2 = copy.copy(ctx)
        ctx2.code = snapshot_code(code_src, root) if frozen else code_src
        out = []
        for j in specs:
            listed.add(str(j.get("name")))
            job = Job(j, fresh.get("defaults") or {}, str(fresh.get("prefix", "")), ctx2)
            if wanted(job):
                out.append(job)
        if out and not (args.fake or args.no_prefetch):
            prefetch(out, ctx2)
        return out

    total = sum(j.est_min for j in jobs)
    say(f"{len(jobs)} jobs | GPUs {gpus or 'none'} x {args.per_gpu} per GPU = {slots} at once | CPUs {cpus} -> "
        f"{ctx.train_workers} loader workers and {ctx.score_workers} scoring workers per job | code {code}")
    if total:
        say(f"estimated {total:.0f} GPU-minutes in all, about {total / max(1, len(gpus) or 1) / 60:.1f} h wall-clock with one job per GPU")
    if cpus // slots < 6:
        say(f"WARNING: only {cpus // slots} CPUs per running job; the 256-px jobs are data-loader bound, expect them to be slower than estimated")

    if args.dry_run:
        for i, job in enumerate(jobs):
            g = gpus[i % len(gpus)] if gpus else "?"
            print(f"\n# --- {job.name} ({job.cfg_rel}, fold {job.fold}) -> {job.run}"
                  f"{' [heavy: whole GPU]' if job.heavy else ''}{' [duplicates Kaggle ' + job.dup + ']' if job.dup else ''}"
                  f"{f' ~{job.est_min:.0f} min' if job.est_min else ''}")
            for step in STEPS:
                env = f"CUDA_VISIBLE_DEVICES={g if step in GPU_STEPS else ''}"
                for cmd in ctx.build(job, step, assume_both=True):
                    line = " ".join(shlex.quote(a) for a in cmd["argv"])
                    print(f"[{step}] {env} {line}" + (f" > {cmd['stdout']}" if cmd["stdout"] else ""))
        return 0

    lock_path = lock(runs, args.force_lock)
    try:
        if not (args.fake or args.no_prefetch):
            prefetch(jobs, ctx)
        return Queue(jobs, ctx, gpus, max(1, args.per_gpu), load_new).run()
    finally:
        try:
            lock_path.unlink()
        except OSError:
            pass


if __name__ == "__main__":
    sys.exit(main())
