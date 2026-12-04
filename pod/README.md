# pod/ — running experiment waves on a RunPod pod

Everything here is plain scripts; nothing is installed as a package. The Mac keeps the code and the
data, the pod only computes. Needs RunPod's **"SSH over exposed TCP"** line (`ssh root@IP -p PORT -i KEY`);
the proxied `ssh.runpod.io` login cannot run commands or copy files.

| file | runs on | what it does |
|---|---|---|
| `sync.sh` | Mac | copies `hotroad/ tools/ configs/ pod/ tests/` and the training data (5 CSV files, `layout.csv`, 11,794 tiles, 1.7 GB) to `/workspace/hotosm/{code,data}` |
| `setup.sh` | pod | installs the missing Python packages (never touches torch / numpy), prints GPUs / CPUs / RAM / disk / shared memory, runs `selfcheck.py` |
| `selfcheck.py` | pod | data, data loading, a model on the GPU, post-processing and scorer in about a minute; prints how the measured speed compares with the estimates |
| `queue.py` | pod | runs a job list, one job per GPU slot: train → single-tile and context inference on the validation fold → score (`lb` profile) → `runs/pod_results.md` |
| `wave1.yaml` | pod | the 18 wave-1 jobs (configs in `configs/w1/`), in priority order |
| `remote.sh` | Mac | `setup`, `dry`, `start`, `status`, `tail`, `log`, `skip`, `stop`, `run` on the pod, one ssh call each |
| `fetch.sh` | Mac | pulls the results table, per-run config / logs / scores and (optionally) caches and checkpoints into `~/대회_data/HOTOSM/runs/pod/` |
| `selftest.yaml` | anywhere | fake jobs that only sleep, to test the scheduling: see the comment in the file |

## The sequence

```bash
export POD_HOST=<ip> POD_PORT=<port>             # POD_KEY defaults to ~/.ssh/id_ed25519
bash pod/sync.sh                                 # code + data (a few minutes, depends on the uplink)
bash pod/remote.sh setup                         # packages, machine report, self-check: must end with SELF-CHECK PASSED
bash pod/remote.sh dry pod/wave1.yaml | head -40 # look at the commands once
bash pod/remote.sh start pod/wave1.yaml          # add --skip-dups to leave out the three jobs Kaggle also runs
bash pod/remote.sh status                        # as often as you like
bash pod/fetch.sh --no-caches                    # results table and logs onto the Mac
```

While the queue runs:

- drop pending jobs: `bash pod/remote.sh skip align light`
- add jobs: append them to `pod/wave1.yaml` (or start with another job file), `bash pod/sync.sh code`; the queue re-reads its
  job file every minute and runs the new jobs from a fresh snapshot of the code
- stop: `bash pod/remote.sh stop` (running steps are killed, finished steps keep their markers; `start` again resumes)

## Things to know

- **Restart behaviour.** A finished step is never repeated. A training that was cut short is moved to
  `<run>.partial-<time>` and started again from epoch 0 (the trainer cannot resume mid-run).
- **Snapshots.** The queue copies the code to `/workspace/hotosm/snapshots/<time>/` and runs from there, so
  `sync.sh code` never disturbs running jobs. Each results line records the snapshot it came from.
- **CPUs matter more than the GPU for the small jobs.** A 256-px ConvNeXt-tiny job needs about 8 data-loader
  workers to keep a 4090 busy. `queue.py` gives every job (CPUs ÷ GPU slots − 1) workers and warns below 6.
  `--per-gpu 2` only pays off with 16 or more CPUs per GPU.
- **Scores.** The table's main column is the context-inference estimate under the `lb` scorer profile, for
  `best.pt` or `last.pt`, whichever is higher; `lb4px` is kept alongside for comparison with earlier numbers
  (reference: r1m fold 0 on the Mac = 0.6230 `lb` / 0.6138 `lb4px` in context mode, 0.5811 `lb` single-tile).
- **AMP.** On a 4090 the trainer uses bfloat16; Kaggle's GPUs use float16 and the Mac none. `base` is in the wave
  so that every comparison is made on the same hardware.
- **Disk.** About 0.5 GB per finished run (checkpoints + caches; 1.9 GB for convnext_large): allow 30 GB for wave 1
  including data, snapshots and downloaded weights.
