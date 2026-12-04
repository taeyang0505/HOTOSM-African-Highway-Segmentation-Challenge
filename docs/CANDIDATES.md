# 후보 장부 — 현재 최고 실제 점수 0.6093 (sub09_ens_r1x5_r2x5_sam2_dino_postv4.csv) 를 넘는 추정치의 설정은 전부 여기에 남긴다

갱신: 2026-12-01 20:06. 1~2절은 `tools/ledger.py` 가 다시 쓴다(직접 고치지 말 것). 3절부터는 손으로 적은 기록이고 그대로 보존된다. 채점 프로필 `lb` (선 F1·TOPO 는 0.25 m/화소 고정, APLS 는 실제 화소 크기).

최고 실제 점수: **0.60933** = r1 x5 + r2 x5 + SAM 2 Hiera-B+ (fold 0) + DINOv2 ViT-B (fold 0) at 1:1:2:1, context inference, post_ctx_v4. 그 전 최고 0.5924 (sub06_ctx_r1x5.csv) 를 넘겼던 설정도 지우지 않는다. 폴드 0 점수의 환산 기준은 계속 sub06_ctx_r1x5.csv (폴드 0 기준 평균 ↔ 0.5924) 이다.

## 1. 5폴드 전체로 잰 설정 (리더보드와 직접 비교 가능)

| 설정 | 5폴드 추정 | 최고 실제 점수 대비 | 산출물 |
|---|---|---|---|
| r1 x5, context, post_ctx_v2 (= sub06) | 0.5935 | +0.0000 (같은 방식 추정치 기준) | submissions/sub06_ctx_r1x5.csv -> leaderboard 0.5924 |
| r1 x5, context, post_ctx_v3 | 0.5959 | +0.0024 (같은 방식 추정치 기준) | configs/post_ctx_v3.yaml |
| r1 x5, context, post_ctx_v4 | 0.5971 | +0.0036 (같은 방식 추정치 기준) | configs/post_ctx_v4.yaml, submissions/sub07_ctx_r1x5_postv4.csv (not submitted) |

## 2. 폴드 0 실험 (RunPod, 문맥 추론 + `post_ctx_v3`, 테스트 조건 1,025장)

기준 = `base`, `base_seed2` 의 최고·마지막 체크포인트 평균 **0.6229** (네 값의 범위 0.0087 → 이보다 작은 차이는 잡음).
예상 리더보드 = 0.5924 + (설정 평균 − 기준 평균). 폴드 하나짜리 추정이라 ±0.005 는 구분되지 않는다.

### 2-1. 기준보다 높은 설정 (버리지 않는다: 설정 파일 `configs/w1/<이름>.yaml`, 가중치·검증 캐시는 `runs/pod/`)

| 이름 | 바꾼 것 | 최고 체크포인트 (F1 / APLS / TOPO) | 마지막 | 기준 대비 | 예상 리더보드 |
|---|---|---|---|---|---|
| `align_field` | Differs from w1/align.yaml: training labels from Train_aligned_field.csv (per-tile shifts blended near tile seams so roads stay continuous across tiles). | 0.6299 (0.611 / 0.629 / 0.678) | 0.6305 (0.610 / 0.632 / 0.678) | +0.0073 | 0.5997 |
| `hiera_bp_t` | SAM 2 Hiera-B+ with a Hiera fine-tuning recipe: 2x input, head lr 3e-4, encoder 1e-4 with layer decay 0.9, wd 0.05, drop path 0.2, 45 epochs. | 0.6301 (0.619 / 0.620 / 0.673) | 0.6301 (0.619 / 0.620 / 0.673) | +0.0072 | 0.5996 |
| `align` | training labels from Train_aligned.csv (per-tile rigid shift removed; validation keeps Train.csv). | 0.6280 (0.611 / 0.627 / 0.672) | 0.6290 (0.612 / 0.629 / 0.671) | +0.0056 | 0.5980 |
| `hiera_bp_s2` | encoder sam2_hiera_base_plus.fb_r896_2pt1 (SAM 2 image encoder, Apache-2.0), in_scale 2.0, lr 2.0e-4, batch 16. | 0.6265 (0.612 / 0.626 / 0.664) | 0.6265 (0.612 / 0.626 / 0.664) | +0.0036 | 0.5960 |
| `align_field_light` | Differs from w1/align_field.yaml: light appearance augmentation as in w1/light.yaml. | 0.6288 (0.611 / 0.624 / 0.680) | 0.6208 (0.604 / 0.611 / 0.678) | +0.0019 | 0.5943 |
| `dp02` | drop_path 0.2 instead of 0.1. | 0.6263 (0.608 / 0.624 / 0.675) | 0.6224 (0.606 / 0.614 / 0.675) | +0.0014 | 0.5938 |
| `e20` | 20 epochs instead of 30. | 0.6241 (0.604 / 0.626 / 0.671) | 0.6241 (0.604 / 0.626 / 0.671) | +0.0012 | 0.5936 |
| `nopresence` | w_presence 0 (no tile-presence loss). | 0.6287 (0.611 / 0.632 / 0.668) | 0.6194 (0.602 / 0.616 / 0.669) | +0.0011 | 0.5936 |

### 2-2. 기준 이하 (다시 돌리지 않도록 기록)

| 이름 | 바꾼 것 | 최고 체크포인트 (F1 / APLS / TOPO) | 마지막 | 기준 대비 | 예상 리더보드 |
|---|---|---|---|---|---|
| `base` | Wave 1 reference: configs/r1m_cnxt.yaml unchanged (ConvNeXt-tiny, 256-px mosaic crops, 30 epochs). | 0.6273 (0.609 / 0.627 / 0.673) | 0.6238 (0.605 / 0.622 / 0.674) | +0.0027 | 0.5951 |
| `cldice` | soft-clDice term on the wide band (w_cldice 0.3; 10 skeleton iterations because that band is ~20 px wide). | 0.6226 (0.605 / 0.623 / 0.665) | 0.6218 (0.604 / 0.622 / 0.665) | -0.0007 | 0.5917 |
| `s15` | in_scale 1.5 (the tile is upsampled to 384 px inside the network), trained from the ImageNet weights. | 0.6228 (0.611 / 0.612 / 0.669) | 0.6209 (0.603 / 0.614 / 0.676) | -0.0010 | 0.5914 |
| `posw2` | positive pixels weighted 2x in the BCE term (pos_weight 2.0). | 0.6213 (0.606 / 0.615 / 0.670) | – | -0.0016 | 0.5908 |
| `align_narrow` | Differs from w1/align.yaml: narrower target bands, 4.0 m and 1.2 m instead of 6.0 m and 2.0 m. | 0.6211 (0.611 / 0.619 / 0.649) | 0.6207 (0.610 / 0.619 / 0.650) | -0.0020 | 0.5904 |
| `base_seed2` | seed 43 instead of 42. | 0.6219 (0.602 / 0.622 / 0.670) | 0.6186 (0.602 / 0.613 / 0.669) | -0.0027 | 0.5897 |
| `hiera_s_s2` | encoder sam2_hiera_small.fb_r896_2pt1 (SAM 2 image encoder, Apache-2.0), in_scale 2.0, lr 2.0e-4, batch 16. | 0.6197 (0.610 / 0.615 / 0.652) | 0.6197 (0.610 / 0.615 / 0.652) | -0.0032 | 0.5892 |
| `cbase` | encoder convnext_base, ImageNet-22k weights (drop_path 0.2, lr 2.0e-4). | 0.6216 (0.605 / 0.618 / 0.669) | 0.6177 (0.599 / 0.615 / 0.669) | -0.0032 | 0.5892 |
| `small` | encoder convnext_small (with r2's settings for it: drop_path 0.2, lr 2.5e-4), in_scale stays 1.0. | 0.6201 (0.599 / 0.617 / 0.677) | 0.6171 (0.597 / 0.613 / 0.673) | -0.0043 | 0.5881 |
| `hiera_bp_s1` | encoder sam2_hiera_base_plus.fb_r896_2pt1 (SAM 2 image encoder, Apache-2.0), in_scale 1.0, lr 2.0e-4, batch 16. | 0.6183 (0.608 / 0.619 / 0.642) | 0.6183 (0.608 / 0.619 / 0.642) | -0.0046 | 0.5878 |
| `light` | light appearance augmentation (colour only; no blur / resampling / noise / JPEG, less cut-out). | 0.6237 (0.606 / 0.616 / 0.679) | 0.6100 (0.594 / 0.596 / 0.672) | -0.0060 | 0.5864 |
| `s20` | in_scale 2.0 (512 px inside the network), trained from the ImageNet weights for the full 30 epochs. | 0.6181 (0.604 / 0.610 / 0.665) | 0.6147 (0.601 / 0.605 / 0.663) | -0.0065 | 0.5859 |
| `cnxt_t_t` | ConvNeXt-tiny (the submitted encoder) with layer decay 0.9 and wd 0.05; everything else as the base. | 0.6148 (0.600 / 0.605 / 0.666) | 0.6155 (0.600 / 0.607 / 0.667) | -0.0077 | 0.5847 |
| `align_light` | aligned training labels AND light appearance augmentation (w1/align.yaml + w1/light.yaml). | 0.6149 (0.600 / 0.605 / 0.667) | 0.6149 (0.600 / 0.604 / 0.669) | -0.0080 | 0.5844 |
| `ctx512` | 512-px training windows cut from 5x5-tile mosaics (size 512, mosaic_ring 2; 14 epochs, batch 8, lr 2e-4 as in r1c_cnxt.yaml). | 0.6165 (0.599 / 0.614 / 0.665) | 0.6129 (0.594 / 0.610 / 0.666) | -0.0082 | 0.5842 |
| `dinov2_b_t` | DINOv2 ViT-B/14 (registers) with a ViT fine-tuning recipe: 2x input (448 px), head lr 3e-4, encoder 1e-4 with layer decay 0.8, wd 0.05, 45 epochs. | 0.6030 (0.595 / 0.599 / 0.630) | 0.6002 (0.589 / 0.599 / 0.630) | -0.0213 | 0.5711 |

## 3. 추가 측정 (2026-12-01 15:50~16:00, 폴드 0, 기준 = 0.6229)

| 설정 | 문맥 추론 점수 | 기준 대비 | 예상 리더보드 | 비고 |
|---|---|---|---|---|
| 앙상블: ConvNeXt 기준 + SAM 2 B+ (`hiera_bp_t`) + DINOv2 ViT-B (256 px 창, 64 px 간격) | **0.6326** | +0.0097 | 0.6021 | `runs/pod/ens.txt` |
| 앙상블: 경계 보정 정렬 라벨 + SAM 2 B+ + DINOv2 | 0.6309 | +0.0080 | 0.6004 | |
| SAM 2 Hiera-B+, 계열 맞춤 설정 (512 px, 45 에폭, 층별 감쇠 0.9) | 0.6301 | +0.0072 | 0.5996 | 선 F1 0.619 로 단일 모델 최고 |
| 앙상블: ConvNeXt 기준 + SAM 2 B+ | 0.6300 | +0.0071 | 0.5995 | |
| DINOv2 ViT-B, 256 px 창 64 px 간격 문맥 추론 | 0.6221 | −0.0008 | 0.5916 | 512 px 창이면 0.6030: ViT 는 학습 크기와 다른 입력에서 손해 |

타일 단독(8방향 TTA, `post_v2`): 기준 0.5838, DINOv2 0.5884, SAM 2 small 512 px 0.5851, 경계 보정 정렬 라벨 0.5903.

## 4. 제출 기록과 그 뒤의 측정 (2026-12-01 저녁)

| 설정 | 폴드 0 문맥 점수 (`post_ctx_v4`) | 실제 리더보드 | 산출물 |
|---|---|---|---|
| **sub09**: r1 ×5 + r2 ×5 + SAM 2 B+ (폴드 0 모델) + DINOv2 B (폴드 0 모델), 1:1:2:1 | 0.6338 | **0.60933** (선 F1 0.6030 / APLS 0.6097 / TOPO 0.6246, 32위) | `submissions/sub09_ens_r1x5_r2x5_sam2_dino_postv4.csv`, `runs/ens_test_C1R1H2V1.npz`, `runs/ens_f0_BRHV_1121.npz` |
| sub08: r1 ×5 + SAM 2 + DINOv2 (r2 없음) | – | 미제출 | `submissions/sub08_ens_r1x5_sam2_dino_postv4.csv`, `runs/ens_test_C1H2V1.npz` |
| sub07: r1 ×5, `post_ctx_v4` | 5폴드 0.5971 | 미제출 | `submissions/sub07_ctx_r1x5_postv4.csv` |

sub09 로 다시 맞춘 환산: 폴드 0 앙상블 0.6338 ↔ 리더보드 0.6093 (차 0.0245). sub06 기준 환산(0.6033)보다 실제가 0.006 높았다.

**현재 최고 0.60933 을 넘는 추정치를 가진 설정: 아직 없음.** 아래는 저녁에 잰 것들로, 전부 최고점 이하이거나 정답을 쓴 상한이다(상한은 후보가 아니라 여지의 크기).

| 시도 | 결과 (기준 대비) | 상태 |
|---|---|---|
| 의사라벨(sub09 선을 테스트 타일 라벨로) 재학습, 5폴드 | 폴드 0 0.6230 vs 0.6265, 앙상블에 넣으면 −0.0005~−0.005 | 기각. 가중치 `runs/pod/pl/` |
| 연결 보강 2단계 모델(OOF 예측으로 학습) | r1 0.6200 → 0.5891, 앙상블 0.6338 → 0.5710 | 기각. `hotroad/refine.py`, `tools/train_refine.py` |
| 가지치기된 곁가지 자리에 3 px 곁가지 | −0.0001~0.0000 | 기각. `tools/exp_twigs.py` (`PostCfg.twig_*`, 기본 꺼짐) |
| 버려진 조각을 선별기로 되살림 | −0.0014~+0.0003 (선별기 AUC 0.50) | 기각. `tools/exp_pieces.py` |
| 라벨 없는 출력선을 선별기로 지움 | −0.0093~−0.0003 (선별기 AUC 0.70) | 기각. `tools/eda_post/false_lines.py` |
| (상한) 놓친 교차점에 노드 | +0.0139 | 교차점 열지도 출력으로 재학습 때 시험 |
| (상한) 라벨 위의 버려진 조각만 되살림 | +0.0052 | 단서 없음 |
| (상한) 라벨 없는 출력선 전부 지움 | +0.0298 | 단서 부족 |

근거와 표: `docs/LB_CALIBRATION.md` 의 "후보정으로 더 얻을 수 있는가".

## 5. 웨이브 2 (데이터 쪽, 2026-12-01 밤, ConvNeXt-tiny 폴드 0, `post_ctx_v4`)

기준(외부 데이터 없음, 같은 채점): 0.6168 (같은 pod 대조), 0.6189 / 0.6202 / 0.6244 (웨이브 1). **현재 최고 0.60933 을 넘는 추정치를 가진 새 설정: 없음** (단일 ConvNeXt-tiny 는 앙상블 sub09 의 폴드 0 점수 0.6338 에 못 미친다).
단일 모델 기준을 넘긴 것은 버리지 않고 남긴다:

| 설정 | 폴드 0 점수 | 대조(0.6168) 대비 | 산출물 |
|---|---|---|---|
| `w2/x_ext30s` 외부 데이터 중 대회와 비슷한 지역만 30% | 0.6212 | +0.0044 | `runs/pod3/w2_x_ext30s_f0/`, 데이터 `external/_merged_v2/Train_style.csv` |
| 대조를 정렬 라벨로 8 에폭 다듬기 (`x_ft_al_base`) | 0.6205 | +0.0037 | `runs/pod3/w2_x_ft_al_base_f0/` |
| `w2/x_ext30` 외부 데이터 전부 30% | 0.6196 | +0.0028 | `runs/pod3/w2_x_ext30_f0/` |
| `w2/x_jct` 교차점 채널 보조 학습 | 0.6196 | +0.0028 | `runs/pod3/w2_x_jct_f0/` |

기준 이하(다시 돌리지 않도록): 가림 증강 0.6111, 다듬기 3종 0.6123 / 0.6144 / 0.6178, 교차점 곁가지 0.6186~0.6189. 근거: `docs/LB_CALIBRATION.md` 의 "웨이브 2 결과".

## 6. 2026-12-02 낮: 새 폴드 0 모델을 sub09 앙상블에 더하면 (폴드 0 문맥 점수, `post_ctx_v4`, `lb`)

sub09 의 폴드 0 앙상블 `runs/ens_f0_BRHV_1121.npz` = **0.6338** (↔ 리더보드 0.60933). 여기에 Mac 에서 학습한 ConvNeXt-tiny 모델을 더했다(`tools/blend_probs.py`).

| 앙상블 (가중치) | 점수 | 선 F1 / APLS / TOPO | sub09 대비 |
|---|---|---|---|
| sub09 앙상블 (5) | 0.6338 | 0.6209 / 0.6241 / 0.6808 | – |
| + `x_alr` 길 단위 정렬 라벨 (1) | 0.6339 | 0.6204 / 0.6235 / 0.6832 | +0.0001 |
| + `x_alr` (1) + `x_ext30sr` 외부·정렬 (1) | 0.6323 | 0.6210 / 0.6189 / 0.6809 | −0.0015 |
| + `x_alr` (1) + `x_ext30sr` (1) + `w1_align_field` (1) | 0.6322 | 0.6200 / 0.6214 / 0.6792 | −0.0016 |
| 같은 셋을 가중치 2 씩 | 0.6291 | 0.6160 / 0.6182 / 0.6783 | −0.0047 |

**현재 최고 0.60933 을 넘는 추정치를 가진 설정: 여전히 없음.** 작은 모델(ConvNeXt-tiny)을 라벨 정렬·외부 데이터로 고쳐 더하는 것은 앙상블을 올리지 못한다.
단일 모델 결과(Mac, 기준 0.6204): `x_alr` 0.6246, `x_ext30sr` 0.6250, `x_ext30sr_alr` 0.6189. `x_ext30wr` 는 20/30 에폭에서 세션 종료로 중단(`runs/w2_x_ext30wr_f0_partial20`), 13:57 에 처음부터 다시 시작.

## 7. 학습 없이 바로 만든 후보 (2026-12-03 16:40)

| 후보 | 폴드 0 앙상블 | 반대 증거 | 파일 |
|---|---|---|---|
| sub09 예측 그대로 + `configs/post_ctx_v5_ens.yaml` (spur 3.5, bridge 16, border 6, junction_move 3.5) | 0.6353 (sub09 설정 0.6338, +0.0015) | r1 5폴드 OOF 에서는 0.5971 → 0.5963 (−0.0008) | `submissions/sub10_ens_sub09_postv5ens.csv` (4,548행, 형식·ID 순서 sub09 와 동일, metres_per_pixel 빈칸, 501 타일 변경) |

리더보드로 환산하면 약 0.6108 기대(+0.0015). 잡음보다 작아 리더보드에서 확인할 것.

**sub10 리더보드 결과 (2026-12-03): 0.6102** (선 F1 0.6023 / APLS 0.6115 / TOPO 0.628) → sub09 0.60933 대비 +0.0009, **새 최고 실제 점수.** 예상 +0.0015 와 방향 일치(선 F1 −0.0007, APLS +0.0018, TOPO +0.0034).

## 8. GPU 웨이브 4 (2026-12-03 저녁, RTX 4090, ConvNeXt-tiny 폴드 0, `post_ctx_v4`)

**현재 최고 0.6102 를 넘는 추정치를 가진 새 설정: 없음.** 단일 모델 기준(`x_alrx` 0.6245 / 0.6237 / 0.6184)을 넘긴 것은 남긴다:

| 설정 | 폴드 0 점수 | 대조 평균(0.6222) 대비 | 산출물 |
|---|---|---|---|
| `w3/x_comb` 정렬 라벨 + 외부 30% + 교차점 채널, 시드 42 | 0.6294 (0.6154 / 0.6169 / 0.6832) | +0.0072 | `runs/pod/w4/w3_x_comb_f0/` (best.pt, val_ctx_w2.npz, test_ctx_w2.npz) |
| `w3/x_comb_s1` 같은 설정, 시드 1 | 0.6261 (0.6156 / 0.6144 / 0.6701) | +0.0039 | `runs/pod/w4/w3_x_comb_s1_f0/` (위와 같음) |

sub09 앙상블에 `x_comb` 을 더하면 0.6344 (`post_ctx_v4`, +0.0006) / 0.6348 (`post_ctx_v5_ens`, −0.0005): 앙상블은 그대로. 같은 레시피를 SAM 2 B+(앙상블에서 가중 2)에 적용한 `w3/hiera_comb` 는 미실행(4090 단독 약 1.5시간). 근거: `docs/LB_CALIBRATION.md` 의 "GPU 웨이브 4".

## 9. 외부 검토 3차 검증 중 나온 후보 (2026-12-04, 폴드 0, `post_ctx_v5_ens`)

| 앙상블 | 폴드 0 점수 | sub10 구성(0.6353) 대비 | 비고 |
|---|---|---|---|
| 정렬 라벨 모델만: `x_comb`(앞 2채널) 1 + `x_alrx` 1 + `hiera_alrx` 2 + DINOv2(w1s64) 1, 문턱 0.30 | **0.6369** (0.6206 / 0.6246 / 0.6963) | +0.0016 | 문턱 0.3965 에서는 0.6362. 흔들림 범위. `x_comb` 은 외부 데이터(보 47장 포함) 사용. 제출하려면 `x_alrx`·`hiera_alrx` 의 테스트 추론 필요(`x_comb` 은 `runs/pod/w4/w3_x_comb_f0/test_ctx_w2.npz` 있음) |
| sub09 (5) + `hiera_alrx` (2) + `x_comb` (1), 문턱 0.35 | 0.6360 | +0.0007 | |

외부 데이터 모델을 뺀 정렬 앙상블(같은 날): `x_alrx` + `x_alrx_s1` + `hiera_alrx` ×2 + DINOv2 = 최고 0.6337 (문턱 0.45), `x_alrx` + `hiera_alrx` ×2 + DINOv2 = 0.6353 (문턱 0.35).
→ 모델 하나만 바꿔도 ±0.003 흔들린다. 0.6369 는 `x_comb` 한 개에 기댄 값이고, 정렬 앙상블의 기대 이득은 0~+0.001(흔들림과 구분 불가). 제출 우선순위 낮음.
테스트 추론: `runs/pod/w3_x_alrx_f0/test_ctx_w2.npz` (Mac, 12-04 13:47), `runs/pod/w3_hiera_alrx_f0/test_ctx_w2.npz` (12-04 세션 종료로 중단, 파일 없음).

## 10. 리더보드에서만 잴 수 있는 후보 (2026-12-04)

| 제출 파일 | 구성 | 로컬 추정 | 비고 |
|---|---|---|---|
| `~/대회_data/HOTOSM/submissions/sub11_sub10_sam2f0f1.csv` | sub10 과 같은데 SAM 2 몫(가중 2)을 폴드 0 모델 1 + 폴드 1 모델(`kaggle/hotroad-sam2-f1`, 같은 레시피 `w1/hiera_bp_t`) 1 로 나눔. 후처리 `post_ctx_v5_ens`, 확률 `runs/ens_test_C1R1H1H1V1.npz` | 없음(폴드 1 모델은 폴드 0 검증 타일을 학습했으므로 로컬에서 못 잼) | 4,548행, ID 순서 sub10 과 같음, metres_per_pixel 빈칸, 바뀐 타일 3,227(거의 좌표만), 빈 타일 1,323 → 1,319. **리더보드 0.61223 (12-04, sub10 대비 +0.0020, 새 최고 실제 점수)** |

## 11. 다음 GPU 비교 실험 (설계서 2026-12-04 항목, 아직 미실행)

코드: `hotroad/losses.py` 에 `w_skel_recall` (Skeleton Recall, 기본 0 = 꺼짐), `hotroad/train.py` 에 `optim.pyramid_head_lr` (ViTPyramid up/down 층을 디코더 학습률로, 기본 꺼짐). 작은 예제로 확인: 놓친 길 0.98, 맞힌 길 0.02, 빈 타일 0.
설정: `configs/w5/hiera_sr.yaml` (SAM 2 정렬 라벨 + best.pt 를 제출 섞기 0.065/0.935·문턱 0.3965 로 고름 + Skeleton Recall 0.2), `configs/w5/dinov2_ctx.yaml` (DINOv2 정렬 라벨, 512 px 크롭·in_scale 1.0, 피라미드 층 학습률 수정, 같은 best.pt 기준).
비교 대상: `w3_hiera_alrx_f0` 2×2 창 0.6294, DINOv2 w1s64 창 0.622. 단일 실행 흔들림 0.005~0.008 이라 한 번으로 결론 내지 않는다.

빈 학습 타일 감사 (설계서 5-1, 12-04 측정, r1 5폴드 OOF + `post_ctx_v5_ens`): 라벨이 빈 학습 타일 1,719장 중 모델이 선을 그리는 타일 225장, 선 25 m 넘고 최대 확률 0.75 넘는 타일 187장(설계서 추정 30~60장보다 많음), 50 m 넘는 타일 106장, 100 m·0.9 넘는 타일 10장. 이 중 몇 장이 라벨 누락이고 몇 장이 모델 오탐인지는 사진을 봐야 앎(미확인). 스크립트: scratchpad `empty_audit.py` (세션 임시 폴더).

| 제출 파일 (12-04 17:30) | 구성 | 폴드 0 비슷한 조합 | 테스트 그래프 (sub10 대비) |
|---|---|---|---|
| `submissions/sub12_sub11_plus_hiera_alrx.csv` | sub11 + 정렬 라벨 SAM 2 `hiera_alrx` (6개 같은 가중), 확률 `runs/ens_test_C1R1H1H1A1V1.npz` | 0.6340~0.6353 | 교차점 2,516 (−0.4%, sub11 은 −1.5%), 길이 +0.4%, 빈 타일 1,303. **리더보드 0.6135 (0.6075 / 0.6141 / 0.6276), 새 최고** |
| `submissions/sub13_sub12_plus_x_alrx.csv` | sub12 + 정렬 라벨 ConvNeXt `x_alrx` (7개 같은 가중), 확률 `runs/ens_test_C1R1H1H1A1X1V1.npz` | 0.6356 | 교차점 2,476 (−2.0%), 길이 +0.3%, 빈 타일 1,300 |
둘 다 4,548행, ID 순서 같음, metres_per_pixel 빈칸. 로컬 차이는 흔들림 안.

## 12. GPU 웨이브 5 결과 (2026-12-04 20:35~20:50, 2×RTX 4090 포드, 폴드 0 문맥 2×2 창, `post_ctx_v5_ens`, `lb`)

| 모델 | 문맥 점수 | 선 F1 (P/R) | APLS | TOPO (P/R) | 문턱 조사 최고 | 산출물 |
|---|---|---|---|---|---|---|
| 비교 기준 `w3_hiera_alrx` (같은 날 다시 잼) | 0.6304 | 0.6166 (0.634/0.600) | 0.6225 | 0.6766 (0.836/0.568) | – | `runs/pod/w3_hiera_alrx_f0/` |
| `w5/hiera_sr` (+ Skeleton Recall 0.2) | 0.6298 | 0.6153 (0.619/0.611) | 0.6176 | 0.6844 (0.818/0.588) | 0.6318 (문턱 0.45) | `runs/pod/w5/w5_hiera_sr_f0/` |
| `w5/hiera_jct` (+ 교차점 채널, 12-04 고친 정답) | 0.6329 | 0.6199 (0.646/0.596) | 0.6251 | 0.6770 (0.843/0.566) | 0.6341 (문턱 0.30) | `runs/pod/w5/w5_hiera_jct_f0/` (확률 3채널, 앞 2채널본 `val_ctx_w2_2ch.npz`) |

- 단일 모델 차이는 흔들림(0.005~0.008) 안. Skeleton Recall 은 재현율을 올리고(선 +0.011, TOPO +0.020) 정밀도를 낮춤.
- 학습 중 간이 점수 최고: sr 0.5383, jct 0.5391 → 문맥 점수와의 차이 약 0.09.

폴드 0 앙상블 (sub12 비슷한 구성 = `ens_f0_BRHV_1121` 5 + `hiera_alrx` 1):

| 앙상블 | 점수 | 선 F1 | APLS | TOPO |
|---|---|---|---|---|
| 기준 | 0.6340 | 0.6191 | 0.6243 | 0.6855 |
| + hiera_sr 1 | 0.6350 | 0.6192 | 0.6246 | 0.6901 |
| + hiera_jct 1 | 0.6349 | 0.6197 | 0.6257 | 0.6871 |
| **+ 둘 다 (각 1)** | **0.6355** | 0.6207 | 0.6242 | 0.6894 |

→ 리더보드 후보: sub12 + hiera_sr + hiera_jct (테스트 확률 내려받는 중). 다르게 학습한 SAM 2 를 더할 때 리더보드는 +0.001~0.002 씩 올랐음(sub11, sub12).

| 제출 파일 (12-04 21:20) | 구성 | 폴드 0 비슷한 조합 | 테스트 그래프 (sub12 대비) |
|---|---|---|---|
| `submissions/sub14_sub12_plus_sr_jct.csv` | sub12 확률(6) + `hiera_sr`(1) + `hiera_jct` 앞 2채널(1), 확률 `runs/ens_test_C1R1H1H1A1V1S1J1.npz`, `post_ctx_v5_ens`, `--fallback runs/ens_r1_5f/test_probs_plus_r2f0.npz` | 0.6355 (기준 0.6340) | 교차점 2,563 (+1.9%), 길이 +0.9%, 빈 타일 1,293 (sub12 1,303), 바뀐 타일 3,250 |
4,548행, ID 순서 sub12 와 같음, metres_per_pixel 빈칸. 같은 명령으로 sub12 를 다시 만들면 바이트 단위로 같음을 먼저 확인. 내려받은 파일 6개 md5 포드와 일치.

배율 TTA (`tools/infer_stitch.py --scales`, 12-04 추가, 기본 1 = 기존과 같음 확인): `hiera_alrx` 폴드 0 에서 1.25배 단독 0.6183, 1 + 1.25 평균 0.6261 (배율 1 은 0.6304) → **손해, 쓰지 않음.** 0.75배도 단독 0.6107, 1 + 0.75 평균 0.6284, 3:1 평균 0.6297 → 모두 배율 1(0.6304) 이하. 배율 TTA 기각(이 모델은 학습 배율 밖에서 재현율이 떨어짐).

### 대형 백본 (12-04 23:00, 폴드 0 문맥, `post_ctx_v5_ens`)

| 모델 | 창 | 문맥 점수 | 선 F1 | APLS | TOPO | 간이 최고 | 비고 |
|---|---|---|---|---|---|---|---|
| `w5/hiera_l` SAM 2 Hiera-L (배치 8) | 2×2 | 0.6267 (문턱 0.30 에서 0.6312) | 0.6130 | 0.6201 | 0.6708 | 0.5440 | 간이 점수는 B+ 보다 +0.005 였으나 문맥 점수는 낮음 |
| **`w5/dinov2_l` DINOv2 ViT-L** | 256 창, 64 간격 | **0.6336** | 0.6177 | 0.6230 | 0.6893 | 0.5465 | **웨이브 5 단일 최고**(DINOv2-B 같은 창 0.622). 2×2 창은 0.6126 |

sub14 비슷한 폴드 0 앙상블(0.6355)에 더하면: + dinov2_l 1 → 0.6347, + dinov2_l 2 → 0.6364, + hiera_l 1 → 0.6349, **+ dinov2_l 1 + hiera_l 1 → 0.6372** (0.6210 / 0.6283 / 0.6913). 파일 `runs/ens_w5/b_*.npz`.
→ 다음 후보 sub15 = sub14 + hiera_l + dinov2_l(256 창). 테스트 확률 받는 중.

전체 데이터 학습: `configs/w5/dinov2_l_all.yaml` (폴드 −1, last.pt), `pod/w5_all_job.sh`, 12-04 23:07 GPU 0 시작, 에폭 214초 → 약 01:45 끝. 로컬 채점 불가(폴드 0 을 학습함), 리더보드로만 확인.

GPU 1 대기열 변경 (12-04 23:22, 사용자 결정): `dinov2_ctx`(DINOv2-B 512 크롭) 취소 → **DINOv2-L 폴드 1** (`configs/w5/dinov2_l_f1.yaml`, `pod/w5_fold_job.sh` 학습 → 테스트 추론, best.pt 는 폴드 1 간이 점수로 고름). `pod/w5_after.sh` 가 `DONE dinov2_l` 뒤 자동 시작. 폴드 0 타일을 학습하므로 로컬 채점 불가, 리더보드로만 확인. 출력 `runs/w5_dinov2_l_f1/`.

### EVA-02 Large 붙이기 확인 (12-05 00:00~)
- 후보 `eva02_large_patch14_448.mim_m38m_ft_in22k_in1k` (timm 기록 라이선스 MIT, 3억 9백만 파라미터). `hotroad/model.py` 의 `_is_plain_vit` 가 이미 `eva02_` 를 ViTPyramid 로 보냄.
- Mac, 가중치 없이: 조립 성공, 입력 256/384/512 모두 같은 크기 출력(RoPE 가 격자를 따라감), 특징 블록 6·12·18·24(DINOv2-L 과 같음), 층별 학습률 52그룹·범위 DINOv2-L 과 동일.
- 정규화: 우리 코드는 ImageNet 평균·표준편차, EVA-02 는 CLIP 값(0.481/0.458/0.408, 0.269/0.261/0.276). 미세조정으로 흡수될 차이로 보지만 미측정.
- 가중치(약 1.2 GB) Mac 내려받기는 회선이 느려 중단 → 포드에서 CPU 로 시험(`runs/eva_check.log`, 12-05 00:10): 사전학습 가중치 적재 확인(12번 블록 가중치가 무작위 초기값과 다름), 역전파 460/460 텐서에 기울기, 입력 256·512 출력 정상. **우리 코드에 그대로 붙음.** 가중치는 포드 캐시에 있음.
- 설정 `configs/w5/eva02_l.yaml` (dinov2_l 와 같은 레시피, 배치 12). **학습 전 30스텝 메모리 시험 필요**(dinov2_l 은 22.4 GB).

### 02:00 이후 포드 계획 (12-05 00:25 걸어 둠, 사용자 결정)
- `pod/w5_after_smoke.sh`: 앞 작업의 `DONE` 뒤 30스텝 메모리 시험 → 23.5 GB 넘거나 실패하면 배치 8 설정으로 → `pod/w5_job.sh`(폴드 0 학습·채점·문턱 조사·테스트 추론). 시험 결과는 `w5_status.txt` 에 `SMOKE ...` 줄.
- GPU 0: `dinov2_l_all` 뒤 **`eva02_l`** (분류 미세조정판 448, 대체 `eva02_l_b8`).
- GPU 1: `dinov2_l_f1` 뒤 **`eva02_l_mim`** (MIM 전용 224, 대체 `eva02_l_mim_b8`). DINOv2-L 폴드 2 대신 새 모델 탐색을 고름.
- `pod/w5_job.sh` 등 세 스크립트: 256 창(w1s64) 채점 조건에 `eva02_` 추가(전엔 `vit_` 만 → EVA 는 2×2 창으로만 채점될 뻔함).
- 예상 끝 약 04:40. 그 뒤 백업 후 포드 반납.

| 제출 파일 (12-05 00:50) | 구성 | 폴드 0 비슷한 조합 | 테스트 그래프 (sub14 대비) |
|---|---|---|---|
| `submissions/sub15_sub14_plus_dl_hl.csv` | sub14 확률(8) + `dinov2_l` 폴드 0 `test_ctx_w1s64`(1) + `hiera_l` 폴드 0 `test_ctx_w2`(1), 확률 `runs/ens_test_C1R1H1H1A1V1S1J1_DL1HL1.npz`, `post_ctx_v5_ens`, `--fallback runs/ens_r1_5f/test_probs_plus_r2f0.npz` | 0.6372 (`runs/ens_w5/b_dl1_hl1.npz`, sub14 비슷한 조합 0.6355) → 리더보드 추정 약 0.612~0.616 | 길이 −0.48%, 교차점 2,540 (−0.9%), 끝점 −0.8%, 빈 타일 1,302 (sub14 1,293), 바뀐 타일 3,250 |
4,548행, ID 순서 sub14 와 같고 Test 의 ID 와 일치, metres_per_pixel 빈칸. 내려받은 대형 모델 파일 5개 md5 포드와 일치. 제출 여부는 사용자 결정.
