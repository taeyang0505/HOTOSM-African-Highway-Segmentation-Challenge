# HOTOSM African Highway Segmentation — road centreline extraction

> 🏆 **18th of 486 active participants (top 4%) on the private leaderboard** of the Zindi HOTOSM African Highway Segmentation Challenge with a private score of 0.59472 (public 0.61543; 817 registered).
> A 10-model U-Net ensemble (SAM 2 Hiera, DINOv2, ConvNeXt) with neighbour-tile context inference and a graph post-processor that writes WKT centrelines directly.

Zindi competition: detect road centrelines in 256 × 256 satellite tiles from African cities and submit them as WKT `MULTILINESTRING` in pixel coordinates.
Score = 0.5 × buffered centreline F1 (1 m) + 0.3 × APLS + 0.2 × TOPO F1. The test tiles come from regions not seen in training, so the whole pipeline is built for generalisation.

Detailed notes (Korean): [docs/STATUS.md](docs/STATUS.md) (decisions, EDA), [docs/CANDIDATES.md](docs/CANDIDATES.md) (every model and ensemble scored), [docs/LB_CALIBRATION.md](docs/LB_CALIBRATION.md) (local score vs leaderboard), [docs/SCORER_NOTES.md](docs/SCORER_NOTES.md) (metric analysis).

## Results

| Submission | What | Public LB |
|---|---|---|
| **A `sub15`** (selected, private **0.59472**) | 10 models, context inference, `post_ctx_v5_ens` | **0.61543** |
| B `kaggle4_ctx` | 4 models retrained on all training tiles on a free Kaggle T4, context inference | 0.61407 |
| B-safe `kaggle4_tileonly` | same 4 models, each tile predicted on its own | 0.58579 |
| `sub12` (previous best) | 6 models, context inference | 0.6135 |
| Zindi benchmark | | 0.2514 |

Local validation is spatial fold 0 (1,025 test-like tiles), scored with a re-implementation of the Zindi metric (`hotroad/metrics.py`, profile `lb`). Fold-0 score of the A ensemble: 0.6372. Differences under ±0.005 are noise; the seed-to-seed spread of a single model is about 0.008.

## Pipeline

```
Train.csv WKT centrelines ─┐
                           ├─ hotroad/raster.py: metric-width band targets (6 m band + 2 m core, sub-pixel exact)
tile PNGs ── augment.py ───┘        │   labels first moved onto the road the model sees (tools/align_roads.py)
                                    ▼
hotroad/model.py: pretrained encoder (SAM 2 Hiera / DINOv2 / ConvNeXt) + U-Net decoder + D-block + tile-presence head
                                    │  hotroad/train.py: BCE + Dice, AdamW, warm-up + cosine, EMA, AMP, spatial 5-fold CV
                                    ▼
tools/infer_stitch.py: context inference. Touching test tiles are stitched into one canvas, sliding windows,
                       flip TTA, tile + 64 px margin kept → probability cache (.npz, uint8)
                                    ▼
tools/blend_probs.py: equal-weight average of the ensemble members' probabilities
                                    ▼
hotroad/postprocess.py: threshold → thinning → pixel graph → spur removal → gap bridging → junction snapping
                        → extend to tile border → smoothing / simplification → empty-tile gate → MULTILINESTRING
                                    ▼
tools/make_submission.py: submission CSV + format validation        hotroad/metrics.py: local scorer
```

### 1. Data and targets
- **Tiles**: 256 × 256 RGB, about 0.3 m/px. Spatial 5-fold split by city block (`tools/make_spatial_folds.py`), so validation tiles never touch training tiles. Fold 0 is the reference for every decision.
- **Tile layout**: `tools/eda_layout.py` recovers which tiles touch each other by edge matching. This is what makes context inference, mosaic training crops and seam-free label alignment possible.
- **Targets**: two channels rasterised from the centrelines at metric widths: a 6 m band (recall, topology) and a 2 m core (position). Post-processing reads `0.065 × band + 0.935 × core`.
- **Label alignment**: the OSM labels sit about 1.2 m (RMS) beside the road, with an independent offset per road. `tools/align_roads.py` moves each training line onto the road predicted by an out-of-fold model, using a smooth displacement field that stays continuous across tile seams (`Train_aligned_roads_x.csv`). Validation and the leaderboard keep the original labels. Worth about +0.006 for a single ConvNeXt.

### 2. Models
All encoders are public `timm` weights. Decoder: U-Net (channels 256-128-64-48-32) with a D-block (dilated convolutions) at the centre and a small tile-presence head. Transformers run on 2× upsampled input (512 px) and feed a feature pyramid.

**Final submission A: 10 members, equal weights**

| # | Model | Encoder | Config | Folds | Trained on |
|---|---|---|---|---|---|
| C | ConvNeXt-tiny U-Net | `convnext_tiny.fb_in22k_ft_in1k` | `configs/r1_cnxt.yaml` | 0–4 averaged | Mac (fold 0) + Kaggle T4 |
| R | ConvNeXt-small U-Net, 1.5× input | `convnext_small.fb_in22k_ft_in1k` | `configs/r2_cnxs_x15.yaml` | 0–4 averaged | Kaggle T4 |
| H | SAM 2 Hiera-B+ | `sam2_hiera_base_plus.fb_r896_2pt1` | `configs/w1/hiera_bp_t.yaml` | 0 | RTX 4090 |
| H | SAM 2 Hiera-B+ | same | `configs/w1/hiera_bp_t.yaml` | 1 | Kaggle T4 |
| A | SAM 2 Hiera-B+, aligned labels | same | `configs/w3/hiera_alrx.yaml` | 0 | RTX 4090 |
| V | DINOv2 ViT-B/14 (registers) | `vit_base_patch14_reg4_dinov2.lvd142m` | `configs/w1/dinov2_b_t.yaml` | 0 | RTX 4090 |
| S | SAM 2 Hiera-B+, + Skeleton Recall loss 0.2 | `sam2_hiera_base_plus.fb_r896_2pt1` | `configs/w5/hiera_sr.yaml` | 0 | RTX 4090 |
| J | SAM 2 Hiera-B+, + junction channel (first 2 channels used) | same | `configs/w5/hiera_jct.yaml` | 0 | RTX 4090 |
| DL | DINOv2 ViT-L/14 (registers) | `vit_large_patch14_reg4_dinov2.lvd142m` | `configs/w5/dinov2_l.yaml` | 0 | RTX 4090 |
| HL | SAM 2 Hiera-L | `sam2_hiera_large.fb_r1024_2pt1` | `configs/w5/hiera_l.yaml` | 0 | RTX 4090 |

C and R are already 5-fold averages, so A contains 18 trained networks in total.
RTX 4090 runs used the scripts in `pod/`; Kaggle runs used `kaggle/build_kernel.py`.

**Submission B: 4 members retrained on all training tiles (fold −1, `last.pt`) on a free Kaggle T4**

| Model | Config | Epochs | T4 time |
|---|---|---|---|
| ConvNeXt-tiny, aligned labels | `configs/final/x_alrx_all.yaml` | 30 | 1.3 h |
| SAM 2 Hiera-B+, aligned labels | `configs/final/hiera_alrx_all.yaml` | 45 | 8.5 h |
| DINOv2 ViT-B/14 | `configs/final/dinov2_b_t_all.yaml` | 45 | 7.7 h |
| SAM 2 Hiera-B+ + orientation head | `configs/w6/hiera_orient_all.yaml` | 45 | 8.5 h |

The orientation head (`aux.orient_bins: 18`) is an auxiliary 1 × 1 classifier of road direction in 10° bins within 6 m of a road (Batra et al., CVPR 2019). It is used in training only; inference and caches are unchanged. Fold 0: 0.6342, against 0.6294–0.6304 for the same model without it.
The fold-0 analogue of this ensemble scores 0.6353 (A: 0.6372).

### 3. Training
- **Loss**: BCE + Dice on both band channels, plus 0.2 × BCE on the tile-presence head. Some configs add Skeleton Recall or the orientation term.
- **Optimiser**: AdamW, linear warm-up then cosine decay, EMA of weights (0.999), gradient clipping 3.0, AMP (bfloat16 on RTX 4090, float16 on T4).
- **CNN recipe**: lr 3e-4, wd 1e-4, batch 16, 30 epochs.
- **Transformer recipe**: lr 3e-4 for the decoder, encoder ×0.33 with layer-wise decay 0.8–0.9, wd 0.05, drop path 0.1–0.2, batch 8–16, 40–45 epochs.
- **Augmentation** (`hotroad/augment.py`): training crops cut from the stitched city mosaic around each tile, rotation by any angle or multiples of 90°, scale 0.8–1.25, flips. Geometry is applied to the centreline coordinates, which are then re-rasterised, so targets never blur. Photometric: colour casts, haze, blur, lower native resolution, sensor noise, JPEG artefacts, because the test imagery comes from other sensors and regions.
- **Checkpoint**: best fold score (leaderboard-style local score every 3 epochs). All-data runs keep `last.pt`.
- **Seeds** are fixed in every config (`seed: 42` unless the config says otherwise).

### 4. Inference
- **Context inference** (`tools/infer_stitch.py`): test tiles that touch each other are placed on one canvas. A 2 × 2-tile window (CNN, Hiera) or a 256 px window with 64 px stride (plain ViTs) slides over it with flip TTA, and overlapping outputs are blended with weights that fall off towards the window border. Each tile keeps its probabilities plus a 64 px margin, so roads stay continuous across tile borders. Gain over tile-only inference: about +0.028.
- Tiles with no neighbour fall back to tile-only 8-view (D4) TTA caches (`--fallback`).

### 5. Post-processing (`hotroad/postprocess.py`, `configs/post_ctx_v5_ens.yaml`)
Threshold 0.40 on the mixed channel → morphological close → thinning with replicate padding → pixel graph → spur removal (< 3.5 m) → gap bridging along the road direction (≤ 16 m) → junction snapping → extension to the tile border → smoothing and simplification → drop short pieces inside the tile and tiles below the presence gate → WKT in pixel coordinates.
The parameters were tuned on 5-fold out-of-fold context caches (4,943 test-like tiles). Further grid searches gave nothing (see the notes below).

## Reproducing

Requirements: `requirements.txt` (PyTorch 2.9, timm 1.0.21, Python 3.10). Data, weights and probability caches are not in the repository because of size and competition rules; they live under `$HOTOSM_DATA` (default `~/대회_data/HOTOSM`). Run data-reading commands with `python -I`.

```bash
PY=python3; D=~/대회_data/HOTOSM

$PY -m pytest tests -q                                                        # unit tests
$PY -I tools/eda_layout.py --data-dir $D/zindi --out $D/eda                    # tile layout
$PY -I tools/make_spatial_folds.py --layout $D/eda/layout.csv --out $D/zindi/folds_spatial.csv

# train one model (fold 0) and predict the test tiles with context
$PY -I tools/train.py --cfg configs/w3/hiera_alrx.yaml --fold 0
$PY -I tools/infer_stitch.py --ckpt RUN/best.pt --data-dir $D/zindi --csv Test.csv --layout $D/eda/layout.csv \
    --window 2 --keep 64 --tta flip --out RUN/test_ctx_w2.npz        # plain ViTs: --window 1 --stride 64

# all-data retrain on a free Kaggle T4 (submission B); the script carries the code, data come from a private dataset
HOTOSM_KAGGLE_OWNER=<kaggle user> $PY kaggle/build_kernel.py --slug hotroad-final-hiera-alrx-all \
    --jobs final/hiera_alrx_all.yaml:-1:45:final
kaggle kernels push -p $D/kaggle/kernels/hotroad-final-hiera-alrx-all

# rebuild the final CSVs (A, B, B-safe) from the caches
bash tools/make_final_submissions.sh
```

`tools/make_final_submissions.sh` reproduces the uploaded files from the caches. On a different machine, 4,547 of 4,548 rows of A came out byte-identical; the remaining differences are float rounding under 1 px. Kaggle script kernels larger than 1 MB can be uploaded as a dataset and started from a one-line notebook cell instead.

## Pretrained weights and external data
Only public `timm` weights: SAM 2.1 Hiera (Apache-2.0), DINOv2 (Apache-2.0), ConvNeXt (Apache-2.0). No external imagery or labels in the final submissions.

## Experiments that did not make it (fold 0 unless noted)

| Idea | Result |
|---|---|
| Label-position tolerance zone in the 2 m loss (`aux.tol_m`, `configs/w6/hiera_ortol.yaml`) | 0.6289, −0.005 against the orientation head alone; more false positives |
| Ignore likely-unlabelled roads in the loss (`tools/find_unlabelled_roads.py`, `configs/w7/`) | 0.6331 single; −0.001 in the ensemble |
| Presence gate on context tiles / redrawing empty tiles at a lower threshold | +0.0014 on fold 0, +0.0002 on 5-fold OOF |
| Threshold / min-length re-tuning of the ensemble post-processing | no gain; `post_ctx_v5_ens` is already at the optimum |
| Junction-channel twigs in post-processing | no gain |
| Continuing neighbour roads into empty tiles (border stubs) | −0.002 to −0.003 |
| Empty-tile classifier on neighbour features | AUC 0.55–0.64, best +0.0001 |
| Scale TTA (0.75×, 1.25×) | −0.002 to −0.004 |
| Occlusion augmentation | −0.006 |

What the label analysis behind these showed: the label offset is a random per-road mapper shift (RMS 1.0 m) that image features cannot predict, so predicting the true road centre is optimal. About 18 % of label length is missed, mostly short roads in tiles where the model sees nothing (median max probability 0.065).

## Repository layout
```
hotroad/    library: io, raster targets, augmentation, dataset, model, losses, training, inference, post-processing, metrics
tools/      command-line entry points (train, infer, infer_stitch, blend_probs, make_submission, align_roads, EDA)
configs/    model and post-processing configs; final/ = all-data Kaggle retrains, w1–w7 = experiment waves
kaggle/     Kaggle kernel builder and notebook cell
pod/        scripts for experiment waves on a GPU server
tests/      unit tests (rasteriser, post-processing, scorer)
docs/       status, candidates, calibration notes (Korean)
```
