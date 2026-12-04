# HOTOSM African Highway Segmentation — 도로 중심선 추출 파이프라인

Zindi 대회용. 현재 상태·EDA 결과·결정 사항은 [docs/STATUS.md](docs/STATUS.md), 채점기 분석은 [docs/SCORER_NOTES.md](docs/SCORER_NOTES.md).

## 흐름

```
Train.csv 의 WKT 중심선 ─┐
                         ├─ raster.py: 미터 폭 띠 타깃(6 m 띠 + 2 m 코어, 부화소 정확도)
타일 PNG ── augment.py ──┘      │
                                ▼
model.py: timm 인코더 + U-Net 디코더 + D-block + 타일 존재 헤드   (losses.py: BCE + Dice [+ clDice])
                                │  train.py: EMA, 공간 블록 폴드, 로컬 리더보드 점수로 체크포인트 선택
                                ▼
infer.py: D4 TTA, 체크포인트 앙상블 → 확률 캐시(.npz)
                                ▼
postprocess.py: 문턱값 → 세선화(경계 복제 패딩) → 화소 그래프 → 잔가지 제거 → 끊김 연결
                → 경계까지 연장 → 평활·단순화 → 빈 타일 게이트 → MULTILINESTRING
                                ▼
tools/make_submission.py: 제출 CSV 작성 + 형식 검증        metrics.py / scorer_raster.py: 로컬 채점
```

## 실행

데이터는 iCloud 밖(`~/대회_data/HOTOSM/zindi`)에 둔다. 데이터를 읽는 명령은 `python -I` 로 실행한다.

```bash
PY=/opt/homebrew/Caskroom/mambaforge/base/bin/python3
D=~/대회_data/HOTOSM

$PY -m pytest tests -q                                            # 단위 테스트 26개
$PY -I tools/preflight_data.py --data-dir $D/zindi                 # 데이터 점검
$PY -I tools/eda_layout.py --data-dir $D/zindi --out $D/eda        # 타일 배치 복원
$PY -I tools/make_spatial_folds.py --layout $D/eda/layout.csv --out $D/zindi/folds_spatial.csv
$PY -I tools/train.py --cfg configs/r1_cnxt.yaml --fold 0          # 학습
$PY -I tools/tune_post.py --probs $D/runs/r1_cnxt_f0/val_probs.npz --data-dir $D/zindi --workers 8 --out configs/post_r1.yaml
$PY -I tools/infer.py --ckpt $D/runs/r1_cnxt_f0/best.pt --data-dir $D/zindi --csv Test.csv --out $D/runs/r1_cnxt_f0/test_probs.npz --tta d4
$PY -I tools/make_submission.py --probs $D/runs/r1_cnxt_f0/test_probs.npz --data-dir $D/zindi --post configs/post_r1.yaml --out $D/submissions/sub_001.csv
```

Kaggle GPU 학습은 [kaggle/README.md](kaggle/README.md).

## 사전학습 가중치·외부 자료

timm 공개 가중치만 쓴다(Hugging Face 모델 카드 기준 Apache-2.0): `convnext_tiny.fb_in22k_ft_in1k`, `tf_efficientnetv2_s.in21k_ft_in1k`, `resnet34/50.a1_in1k`.
외부 데이터는 아직 쓰지 않았다. 쓰게 되면 출처와 라이선스를 여기와 Zindi 토론 게시판에 적는다.

## 리더보드 최고 제출: sub12 (공개 보드 0.6135 = 선 F1 0.6075 / APLS 0.6141 / TOPO 0.6276, 2026-12-04)

파일: `submissions/sub12_sub11_plus_hiera_alrx.csv` (md5 `84ca2eff67987a647a6a082366e50aef`). 현재 코드로 아래 명령을 다시 돌리면 바이트 단위로 같은 파일이 나온다(2026-12-04 확인).

구성: 문맥 추론(`tools/infer_stitch.py`, 이웃 타일을 붙인 캔버스) 확률 6개를 같은 가중으로 평균.

| 기호 | 모델 | 설정 | 폴드 |
|---|---|---|---|
| C | ConvNeXt-tiny U-Net | `configs/r1_cnxt.yaml` | 0~4 평균 |
| R | ConvNeXt-small U-Net (1.5배 입력) | `configs/r2_cnxs_x15.yaml` | 0~4 평균 |
| H | SAM 2 Hiera-B+ | `configs/w1/hiera_bp_t.yaml` | 0 |
| H | SAM 2 Hiera-B+ | `configs/w1/hiera_bp_t.yaml` | 1 |
| A | SAM 2 Hiera-B+, 정렬 라벨 | `configs/w3/hiera_alrx.yaml` | 0 |
| V | DINOv2 ViT-B/14 (256 px 창, 64 px 간격 `--window 1 --stride 64`) | `configs/w1/dinov2_b_t.yaml` | 0 |

```bash
# 각 모델 테스트 문맥 확률 (ViT 가 아닌 모델은 --window 2)
$PY -I tools/infer_stitch.py --ckpt RUN/best.pt --data-dir $D/zindi --csv Test.csv --layout $D/eda/layout.csv --window 2 --keep 64 --tta flip --out RUN/test_ctx_w2.npz
# 6개 평균 → 제출
$PY -I tools/blend_probs.py --probs C.npz R.npz H0.npz H1.npz A.npz V.npz --weights 1 1 1 1 1 1 --out $D/runs/ens_test_C1R1H1H1A1V1.npz
$PY -I tools/make_submission.py --probs $D/runs/ens_test_C1R1H1H1A1V1.npz --data-dir $D/zindi --post configs/post_ctx_v5_ens.yaml \
    --fallback $D/runs/ens_r1_5f/test_probs_plus_r2f0.npz --workers 8 --out $D/submissions/sub12_sub11_plus_hiera_alrx.csv
```

`--fallback` 은 이웃이 없는 타일용 타일 단독 확률(r1 5폴드 + r2 폴드 0, 5:2). 가중치(.pt)와 확률 캐시(.npz)·대회 데이터는 용량·규정 때문에 저장소에 넣지 않는다(`~/대회_data/HOTOSM/runs/`). 후보·점수 기록은 `docs/CANDIDATES.md`, `docs/LB_CALIBRATION.md`.
