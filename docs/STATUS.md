# 현재 상태 (2026-12-01)

Zindi **HOTOSM African Highway Segmentation Challenge**. 마감 **2026-12-13 21:00 KST** (12:00 UTC; 제출 접수는 **20:30 KST** 에 닫힘, 비공개 점수 공개 12-14 21:00 KST; Zindi API `end_time` / `submissions_closed_at` / `reveal_time`, 2026-12-02 확인), 하루 3회·총 80회 제출, 최종 2개 선택.
목표: 공개 리더보드 **0.65 이상, 3위 이내**(2위 0.647, 10위 0.631, 50위 0.596, 벤치마크 0.2514. 1위 0.984는 유출로 추정).

## 0. 2026-12-02 재검토 요약 (자세한 것은 `docs/LB_CALIBRATION.md` 의 "넓게 다시 보기")

- 최고 실제 점수 0.60933 (sub09, 12-02 기준 37위). 1~3위(1.000 / 0.999 / 0.984)는 정답 복사, 4위 0.658, 9~15위 0.628~0.638.
- 리더보드 전 팀의 지표별 점수는 공개 API 로 받는다: `https://api.zindi.world/v1/competitions/hotosm-african-highway-segmentation/participations?page=N&per_page=50` → `eda/metric/leaderboard_2026-12-02.csv`.
- 세 지표의 타일 가중이 다르다(선 F1 = 라벨 길이, TOPO ≈ 노드 수², APLS = 타일당 1). 분석 도구 `tools/eda_metric/`.
- 다시 확인된 한계: ① 라벨 위치(길마다 제각각) ② 구역별 지도화 방식(샛길망을 그린 구역인지는 그 구역 라벨로만 알 수 있음) ③ 모델 출력이 0/1 로 굳어 있어 문턱으로 정밀도·재현율을 맞바꿀 수 없음.
- 접은 아이디어: 타일별 설정 선택, 넓은 띠 게이트(+0.001), 넓은 문맥으로 구역 판별(AUC 0.90, 정밀도 10%), 전역 배치 복원으로 주변 학습 라벨 가져오기(AUC +0.00~0.03).
- 채점에 쓰이는 화소 크기 가정에 점수가 매우 민감하다(0.25 → 0.24 로 +0.009). `metres_per_pixel` 열은 계속 빈칸, 조작하지 않는다.
- 팀원 전달 묶음: `handover/HOTOSM_pipeline_handover_2026-12-02.zip` (만드는 재료는 `~/대회_data/HOTOSM/handover_build/`).
- Kaggle 커널 `hotroad-sam2-f1` (SAM 2 Hiera-B+ `w1/hiera_bp_t.yaml`, 폴드 1, 45 에폭, lean: 검증·테스트 문맥 캐시) 2026-12-02 16:47 시작. 이번 주 남은 한도(약 9시간, 토 09:00 소멸)를 쓰는 것. 끝나면 `kaggle kernels output hongtaeyang/hotroad-sam2-f1 -p runs/kaggle/hotroad-sam2-f1`.
- 2026-12-02 밤: 외부 검토의 지적을 검증(`docs/LB_CALIBRATION.md` 16). 맞은 것: 흔적 시험의 버그(고치니 진짜만 붙이면 +0.016~0.023), 폴드 경계에서 끊기는 정렬 라벨(→ `Train_aligned_roads_x.csv`). 틀린 것: 가장자리 타일의 검정 채움.
- wave 3 설정 `configs/w3/` 11개, 실행 `pod/w3_job.sh` (문턱 훑기 포함). Kaggle `hotroad-sam2-f1` 완료(폴드 1 0.6186). 이번 주 Kaggle GPU 한도 30시간 소진(12-02 밤 `hotroad-w3-bce` 는 한도 초과로 시작되지 않음) → 12-05(토) 09:00 KST 에 다시 채워짐.
- **앙상블은 포화**: 가진 24개 모델을 전부 섞어도 sub09 구성(폴드 0 에서 0.6338)을 넘지 못한다(0.6287~0.6322). 폴드 완성·모델 추가로 기대할 수 있는 것은 0.61~0.615.
- 끝까지 검증하지 못한 것: Hiera-L, ConvNeXt-large, SAM v1 ViT, 입력 4배, 60 에폭, 문맥 크기(512 px) 학습의 제대로 된 재시험, 스태킹, 배율 TTA, 그래프 직접 예측 모델.

## 1. 폴더

| 무엇 | 어디 |
|---|---|
| 코드(이 폴더) | `~/Desktop/대회/HOTOSM` — Desktop은 **iCloud 동기화 + 저장 공간 최적화** 대상이라 큰 파일을 두면 클라우드로 밀려난다 |
| 데이터·실행 결과 | `~/대회_data/HOTOSM/` (iCloud 밖) — `zindi/`(Train.csv, Test.csv, SampleSubmission.csv, images/ 11,794장), `runs/`, `eda/`, `synth/` |
| 원본 zip | `~/Downloads/HOTOSM_Train(2).zip`, `HOTOSM_Test(2).zip` |

파이썬: `/opt/homebrew/Caskroom/mambaforge/base/bin/python3` (torch 2.9.1 + MPS, timm 1.0.21). 데이터를 읽는 실행은 `python -I tools/....py` 로.
사전학습 가중치 5종은 HF 캐시에 이미 있음(convnext_tiny, tf_efficientnetv2_s, resnet34/50, dinov2 vit-s — 전부 Apache-2.0).

## 2. 데이터에서 확인한 사실 (EDA)

- 타일 256×256 RGB PNG, 알파 없음, 빈 영역 거의 없음. **mpp 0.2477~0.2985**(줌 19 타일: 0.298582·cos(위도)).
  1 m = 약 3.4 px, 타일 한 변 = 약 75 m.
- **세 도시가 train·test 양쪽에 다 있다**(대회 설명의 "학습에 없는 지역"과 다름). mpp로 도시 구분:
  프리타운 0.2953~0.2954, 나이로비 0.2985, 스텔렌보스 0.2477~0.2478.

| | 프리타운 | 나이로비 | 스텔렌보스 |
|---|---|---|---|
| train 7,246 | 6,996 (96.5%) | 144 | 106 |
| test 4,548 | 4,185 (92.0%) | 205 | 158 |
| 빈 타일(train) | 24.4% | 4.9% | 1.9% |
| 타일당 도로 길이 중앙값 | 97 m | 137 m | 113 m |

- 좌표: (0,0)=좌상단 모서리, 0~256, 0.01 px 반올림(`3.73e-9` 같은 표기 있음), 선 끝의 73%가 타일 경계 위.
- **ID는 무작위**(인접 타일의 ID 차 중앙값 3,810). 영상 경계 프로파일 매칭으로 인접 관계를 복원함
  (`tools/eda_layout.py` → `eda/layout.csv`): 199개 덩어리, 타일의 97%가 20장 이상 덩어리에 속함.
- **train 타일과 test 타일은 서로 붙어 있지 않다**(인접 링크 약 18,500개 중 train–test는 1~2개).
  train 은 129개 덩어리(최대 2,326장), test 는 72개 덩어리(최대 988장)이며 그 사이에 한 타일 폭 이상의 빈 띠가 있다.
  test 타일의 72% 는 이웃 8장이 모두 test 안에 있다.
  → 검증도 블록 단위여야 한다: `zindi/folds_spatial.csv`(10×10 셀, 5폴드, 폴드당 약 1,450장).
- 눈으로 확인한 라벨 문제(`eda/sheet_train.jpg`): 선이 보이는 도로에서 수 m 벗어난 타일이 흔하다(ID_010452, ID_006189, ID_000568),
  보이는 큰 흙길이 라벨에 없다(ID_012743), 중앙분리 도로는 두 줄(ID_007368), 숲속 오솔길도 라벨에 있다(ID_012234).

## 3. 채점기 (자세한 것은 `docs/SCORER_NOTES.md`)

주최 측 엔지니어의 공개 저장소에서 알고리즘을 읽어 `hotroad/scorer_raster.py`로 재구현했고,
그 저장소 테스트의 기대값(APLS 6/21·0.444·0.737, TOPO (5,0,0)·(2,1,3) 등)과 일치한다. **Zindi 운영본과 같은지는 제출로 확인 필요.**

정답 선을 조금 바꿔 채점한 결과(train 7,246장):

| 변형 | 점수 | 선 F1 | APLS | TOPO |
|---|---|---|---|---|
| 정답 그대로 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.5 m 평행 이동 | 0.993 | 1.000 | 0.987 | 0.985 |
| 1.0 m 이동 | 0.949 | 0.923 | 0.973 | 0.976 |
| **1.5 m 이동** | **0.720** | **0.479** | 0.959 | 0.966 |
| 2.0 m 이동 | 0.671 | 0.394 | 0.946 | 0.949 |
| 경계 쪽 선 끝을 3 m 줄임 | 0.954 | 0.972 | 0.945 | 0.923 |
| 경계 쪽 선 끝을 5 m 줄임 | 0.807 | 0.949 | 0.702 | 0.608 |
| 빈 타일마다 가짜 도로 1개 | 0.918 | 0.981 | **0.757** | 1.000 |
| 완벽한 띠 → 우리 후처리 | 0.979 | 0.999 | 0.979 | 0.932 |

읽는 법:
1. **위치 1~1.5 m 사이가 절벽**이다(점수의 50%인 선 F1이 0.92 → 0.48). 라벨이 도로에서 벗어난 타일이 점수 상한을 정한다.
2. **선은 타일 경계까지 닿아야 한다.** 5 m 모자라면 TOPO가 0.61로 떨어진다(우리 후처리는 복제 패딩 + 경계 연장으로 처리).
3. **빈 타일에 도로를 내면 그 타일 APLS가 0**으로 평균에 들어간다. 빈 타일이 24%라 최대 0.07점이 걸려 있다 → 타일 단위 게이트(`gate_presence`, `tile_min_len_m`).
4. 우리 후처리 자체의 상한은 0.979. 남은 손실은 TOPO이고 노드가 수백 개인 몇몇 타일(ID_008719, ID_000602 등)에 몰려 있다.

## 4. 규정 관련 결정

- 외부 데이터: CC0 / CC BY / CC BY-SA 등 상업 이용 가능한 공개 라이선스 + 출처 공개. 가중치는 "누구나 받을 수 있는" 것.
- **금지(유출)**: `hotosm/fAIr-guru-td-highways`·`fAIr-guru-td-buildings`, 세 도시 좌표 범위의 OSM, fAIr `unet_roads` 가중치. (SCORER_NOTES §3)
- 주최 측 미답변이라 **쓰지 않는 것**: DINOv3 가중치, 테스트 밖 지역의 OSM+공개 영상.
- **테스트 영상의 전이적(transductive) 사용** — 2026-12-01 08:20 게시판 재확인:
  - Zindi 운영진(ZINDI STAFF 표시 계정 meganomaly)의 2026-08-17 공지 https://zindi.world/discussions/34459 :
    테스트 영상에 대한 의사라벨링·자기학습은 "this and future challenges" 에 대해 허용. 조건은 ① 전 과정 완전 자동(사람이 테스트 영상을 보고 라벨·수정 금지),
    ② 후처리는 일반화 가능한 코드 규칙만(특정 테스트 영상을 겨냥한 하드코딩 금지), ③ 문서화하고 제출 코드로 재현 가능.
  - 이 대회 게시판에는 같은 질문이 미답변으로 남아 있다: 의사라벨링 3건(36494, 36725, 36774), **이웃 테스트 타일을 이어 붙인 추론 2건(36485: 11-25, 36774: 12-01)**.
  - 판단: 의사라벨링은 운영진 공지로 근거가 생겼다. 이웃 타일 문맥 추론은 공지에 명시되지 않았지만 같은 범주(라벨 없이 테스트 영상만, 완전 자동)이고 더 약한 사용이다.
    다만 "data leak" 조항은 주최 측 재량이므로 **어느 쪽이든 실제 제출 여부는 사용자가 정한다.** 후보 파일은 방식별로 따로 만들고 이름에 표시한다
    (`_ctx`: 문맥 추론, `_pl`: 의사라벨링). 최종 2개 선택 때 전이적 방법을 쓰지 않은 제출을 하나 남겨 두는 것을 권장.
- 컴퓨트: 규정 원문 "You may only use tools available to everyone i.e. no paid services or free trials that require a credit card." (GPU·시간 제한 없음).
  2026-12-01 사용자 결정: 제출물이 무료 환경에서 재현되면 된다는 해석으로 **RunPod(RTX 4090 ×4)를 실험에 사용**. 모델은 Kaggle 무료 T4 에서 폴드당 약 70분 규모를 유지하고,
  최종 제출에 쓰는 가중치는 가능하면 같은 코드·시드로 Kaggle 에서 다시 학습한다(한도 주 30시간, 12/5·12/12 갱신).
  pod 접속: `ssh -p <port> -i <key> root@<ip>` (pod 를 다시 띄우면 주소가 바뀐다). 작업 폴더 `/workspace/hotosm/{code,data,runs}`.
- 재현성: 시드 고정, 코드 전체 제출 가능해야 함(상위 10위는 48시간 내 코드 제출).

## 5. 외부 데이터 조사 요약 (라이선스는 원 출처에서 확인)

| 순위 | 데이터 | 내용 | 라이선스 | 크기 | 판단 |
|---|---|---|---|---|---|
| 1 | SpaceNet 3 (하르툼 우선) | 0.30 m 위성, 손으로 그린 중심선 | CC BY-SA 4.0 | 하르툼 RGB 2.9 GB(16bit) / 전체 28 GB | 주최 측이 예시로 든 데이터. S3 익명 접근. Kaggle `ollibolli/spacenet-3`(8bit, 10 GB, 중심선 geojson 없음) |
| 2 | SpaceNet 5 (뭄바이 우선) | 0.31 m, 중심선 | CC BY-SA 4.0 | 뭄바이 5.2 GB | 사용 가능. 라벨에 osm_id 있음 → 공개 시 명시 |
| 3 | OpenEarthMap 중 CC BY 지역 | 아프리카 15개 지역 547장, 0.25~0.5 m, 도로 면 마스크 | 지역별 CC BY 4.0 | 9.1 GB | 사용 가능(마스크라 세선화 필요). 말라위 dowa·보고타는 제외 |
| 4 | SROADEX | 스페인 0.5 m, 도로 마스크 25만 장 | CC BY 4.0 | 41 GB | 주최 측 예시. 장면이 많이 다름 |
| – | DeepGlobe, CHN6-CUG, OpenSatMap, LandCover.ai, City-Scale, RoadTracer, Massachusetts | | 비상업/구글 영상/불명 | | **사용 불가** |

HOT 자체 실험에서는 SpaceNet 3만으로 학습한 모델의 전이가 나빴다(0.38/0.36/0.32). 테스트의 92%가 프리타운이고 train에 프리타운이 7천 장 있으므로
**외부 데이터는 후순위**다. 쓴다면 사전학습용(하르툼 → 미세조정)으로만.

합성 데이터로 할 만한 것(전부 train 데이터만 사용): ① 복원한 배치로 **인접 train 타일을 이어 붙인 모자이크에서 임의 크롭**(경계를 넘는 도로를 보게 됨),
② 색·해상도·압축 변형, ③ 나무·차량을 흉내 낸 가림.

## 6. 파이프라인 (구현·검증 완료)

`hotroad/`: io(WKT·제출 검증), raster(부화소 정확도 띠 타깃), augment, dataset, model(timm 인코더 + U-Net + D-block + 존재 헤드),
losses(BCE+Dice, 선택적 clDice), train(EMA, 로컬 점수로 체크포인트 선택), infer(D4 TTA·앙상블·확률 캐시),
skeleton·postprocess(세선화 → 그래프 → 가지치기 → 끊김 연결 → 경계 연장 → WKT), scorer_raster(주최 측 방식), metrics.
`tools/`: preflight_data, eda_labels, eda_layout, make_spatial_folds, tune_post, make_submission, make_synth, blend_probs, make_probes,
lb_estimate(리더보드 추정), gate_study·rescue_study(빈 타일 규칙), eda_offsets(라벨 어긋남), eda_apls·eda_apls_roads(APLS 손실 귀속),
eda_overlay(정답·예측 겹쳐 보기), infer_mosaic(이웃 문맥 추론, 검증 측정용).
`hotroad/dataset.py::Neighbourhood` + `aug.mosaic_prob`: 인접 학습 타일을 이어 붙인 모자이크에서 학습 크롭을 뽑는다(`configs/r1m_cnxt.yaml`).
`tests/`: 36개 통과(채점기 두 종의 주최 측 기대값 일치 포함). 합성 데이터로 학습 → 추론 → 제출 파일 검증까지 한 번에 돌아가는 것 확인.

## 6-1. 학습·추론 실행 현황 (2026-12-01 08:00 기준)

| 어디 | 무엇 | 상태 | 결과 위치 |
|---|---|---|---|
| Mac (MPS) | `r1_cnxt` 폴드 0 | 완료 (원점수 0.4739) | `~/대회_data/HOTOSM/runs/r1_cnxt_f0/` |
| Kaggle `hotroad-r1-folds` | `r1_cnxt` 폴드 1~4 | 완료 (0.4805 / 0.4810 / 0.4485 / 0.4534, 4.75 시간) | `runs/kaggle/hotroad-r1-folds/runs/r1_cnxt_f{1..4}/` |
| Kaggle `hotroad-r2-f0` | `r2_cnxs_x15` 폴드 0 | 완료 (0.4842, 2.3 시간) | `runs/kaggle/hotroad-r2-f0/runs/r2_cnxs_x15_f0/` |
| Kaggle `hotroad-r2-f12`, `hotroad-r2-f34` | `r2_cnxs_x15` 폴드 1~4 | **실행 중** (07:27 시작, 커널당 약 4.6 시간) | 끝나면 `kaggle kernels output hongtaeyang/<slug> -p runs/kaggle/<slug>` |
| Mac (MPS) | `r1m_cnxt`(r1 + 모자이크 크롭 학습) 폴드 0 | **실행 중** (08:02 재시작, 약 2시간) | `runs/r1m_cnxt_f0/`, 로그 `runs/r1m_cnxt_f0.log` |

- **로컬 장시간 실행은 코드 고정본에서 돌린다**: `bash tools/run_frozen.sh <실행 폴더> train.py --cfg configs/<설정>`.
  07:50 에 시작한 `r1m_cnxt` 가 12분 만에 죽었다. 실행 중에 `hotroad/postprocess.py` 를 고쳤더니, 평가 때 새로 뜨는 워커 프로세스가
  바뀐 코드를 읽어 `PostCfg` 필드가 어긋났기 때문이다(macOS 는 워커를 spawn 으로 띄운다). 고정본은 `<실행 폴더>/code/` 에 남는다.
- 폴드별 캐시를 한 폴더에 모아 둔 링크: `runs/oof_r1/f{0..4}.npz`(검증, 8방향 TTA), `runs/test_r1/f{0..4}.npz`(테스트).
- 5폴드 테스트 평균: `runs/ens_r1_5f/test_probs.npz`, r2 폴드 0 을 5:2 로 섞은 것: `runs/ens_r1_5f/test_probs_plus_r2f0.npz`.
- Kaggle 로그인은 이 Mac 의 `~/.kaggle/kaggle.json`(사용자가 만들어 둔 것)을 CLI 가 읽는다. 데이터는 비공개 데이터셋
  `hongtaeyang/hotosm-road-tiles`(대회 zip 두 개, CC BY-SA 4.0).
- 커널은 `kaggle/build_kernel.py` 가 만든다(코드·폴드·배치 파일이 스크립트 안에 들어 있다). 상태 대기는 `bash kaggle/wait_kernels.sh <slug>...`.
- Kaggle GPU 사용량(주 30 시간, 토요일 09:00 KST 초기화): 이번 주 약 7 시간 사용 + 실행 중 9.2 시간 예정.

## 6-2. 제출 후보 (Zindi 에는 아직 아무것도 제출하지 않았다)

| 파일 (`submissions/`) | 내용 | 로컬 추정 (벡터 B / 래스터 A) |
|---|---|---|
| `sub03_r1f0_rastertuned.csv` | r1 폴드 0 한 개 | 5폴드 기준 0.632 / 0.523 수준 |
| `sub04_r1r2f0_blend.csv` | r1 폴드 0 + r2 폴드 0 | 폴드 0 기준 0.648 / 0.547 (쉬운 폴드라 낙관적) |
| **`sub05_r1x5_r2f0.csv`** | r1 5폴드 + r2 폴드 0 (5:2), `post_r1_raster.yaml` | 단일 모델 0.632 / 0.523 + 앙상블 이득(미측정, 통상 +0.005~0.01) |

첫 제출의 리더보드 점수로 운영 채점기를 가린다: 0.63~0.65 면 벡터 B, 0.52~0.55 면 래스터 A.

## 6-3. 오늘 분석으로 확정된 것 (근거는 `docs/LB_CALIBRATION.md`)

1. **선 F1 은 라벨 잡음으로 막혀 있다.** 라벨이 도로마다 축당 1.25 m(표준편차)씩 제각각 밀려 있고 이웃 타일과도 거의 무관하다.
   정답을 써서 옮기면 +0.08 이지만 영상에서 예측할 수 없다. 모든 참가자 공통.
2. **후처리는 포화.** 게이트·구제·연결 규칙·재조정 모두 ±0.001.
3. **APLS 손실은 끊김이 아니라 "놓친 도로"**, 그중에서도 타일 모서리를 스치는 짧은 도로다. 놓친 도로의 절반은 영상에 신호가 없다.
4. **이웃 타일 문맥 추론이 +0.026(벡터)·+0.037(래스터).** 지금까지 찾은 것 중 가장 큰 개선이지만 규정 확인이 필요하다(아래).
5. 배치 복원은 정확하다: 인접 학습 타일 쌍의 98% 에서 라벨선이 경계를 0.000 px 오차로 이어진다.
6. 리더보드: 1위 0.984 는 누출로 보이고, 정상권 선두는 0.647. 0.65 는 "정상 풀이 중 1등" 수준이다.

## 6-4. 결정 대기 (사용자)

1. **Zindi 제출을 누가 할지.** 사용자가 직접 올리거나, 내장 브라우저로 올리도록 허락하거나. 하루 3회 한도는 이월되지 않는다.
2. **이웃 타일 문맥 추론을 테스트에 써도 되는지 주최 측에 물을지.** 공개 게시판에 물으면 경쟁자도 아이디어를 본다. 이메일(zindi@zindi.africa)로 물으면 비공개.
   질문 초안: "At inference time, may a solution feed each test tile to the network together with its neighbouring test tiles
   (found by matching tile borders, using only the provided test images - no labels, no coordinates, no external data)?"
   답이 오기 전까지 제출물은 타일 하나씩 추론한 것만 쓴다.
3. 코드 제출 형식: 규정에 "Custom packages in your submission notebook will not be accepted" 가 있다. 우리 `hotroad/` 는 pip 패키지가 아니라
   함께 제출하는 소스 폴더라 문제없다고 보지만, 최종 제출 때는 노트북 한 개에서 전부 실행되도록 묶는다.

## 7. 다음 할 일

1. `r1m_cnxt` 폴드 0 이 끝나면 r1 과 비교(타일 단독 추론, 그리고 참고용으로 문맥 추론). 이득이면 이후 학습은 모자이크 크롭을 기본으로.
2. `r2` 폴드 1~4 가 끝나면 r1·r2 5폴드 OOF 로 앙상블 가중과 후처리를 다시 맞추고 `sub06` 생성.
3. 첫 제출 뒤: 리더보드와 두 추정치를 대조해 채점기 확정, `docs/LB_CALIBRATION.md` 기록 표에 적기.
4. (주최 측이 허용하면) 문맥 추론 파이프라인 완성: 모자이크 학습 모델 5폴드, 이웃 포함 후처리, 테스트 추론.
5. 배율 TTA, 세 번째 인코더는 그다음.

## 외부 데이터 후보 (2026-12-01 18:10 조사, 아직 아무것도 내려받지 않음)
OpenAerialMap 드론 영상(CC-BY 4.0) + OSM highway(ODbL)를 `tools/make_external_tiles.py` 로 대회 형식(줌 19, 256 px)으로 변환하는 계획.
1. Dar es Salaam Msimbazi River Delta (OMDTZ & HeiGIT, 2023, 5 cm, 1.63 GB COG, OAM `6a7c3a93a45360fc942a70ec`): Tandale 등 OSM 도로 밀도 29.6 km/km² (프리타운 Kroo Bay 18.4).
   2023 영상이라 2015~16 영상으로 그린 OSM 과 수 m 어긋날 수 있음 → 받기 전 TMS 타일 몇 장으로 겹쳐 보기.
2. Dar selected subwards (2020 표기, 6.1 cm, 1.28 GB): 2015 Ramani Huria 영상 재업로드로 추정, OSM 정렬이 더 좋을 가능성.
3. Zanzibar ZMI (7 cm, 항목당 0.2~0.5 GB): Ng'ambo 28.6 km/km², OSM 이 이 영상으로 그려짐.
제외: Maxar(CC BY-NC), Kampala Nakamiro·RAMP(NC), Open Cities AI(대회 기간 한정 조건), DeepGlobe, **프리타운·Western Area 의 모든 OAM 영상(HOT DroneTM 2025 = 대회 영상 출처로 추정)**.
규정: 대회 페이지는 "CC0, CC BY 4.0, CC BY-SA 4.0 또는 다른 공개 라이선스" + 출처·라이선스 공개를 요구. ODbL(OSM) 언급은 없음 → 주최 측 확인 권장.

## 외부 데이터 수집 현황 (2026-12-01 20:15)

위치 `~/대회_data/HOTOSM/external/<지역>/` (`images/`, `Train.csv`, `SOURCE.json` = 영상 출처·라이선스, `OSM_SOURCE.json`, `osm_ways.json`, `overlay.jpg`).
대기열 `external/queue.txt` (OpenAerialMap id, 이름) 을 `external/run_queue.sh` 가 순서대로 처리한다(끝난 지역은 건너뜀, 로그 `queue.log`, 쓰는 코드는 `external/code/` 의 고정 사본).

| 단계 | 도구 | 비고 |
|---|---|---|
| OSM 도로 | `tools/osm_highways.py` | Geofabrik 국가 추출(`external/osm/*.osm.pbf`, ODbL)을 pyogrio 로 읽음. 공개 Overpass 서버는 이날 전부 응답 불능이었다. |
| 영상 타일 | `tools/fetch_oam_tiles.py` | OAM 타일 서버의 z19 타일. 라이선스가 CC-BY / CC-BY-SA 4.0 이 아니면 거부, 테스트 구역 5 km 안이면 거부, **순백·순흑이 3% 넘는 타일은 버림**(영상 범위 밖을 흰색으로 채워 보냄: 아크라 4곳에서 40~77%). |
| 품질 점검 | `tools/external_qa.py` | r1 폴드 1~3 모델로 예측 → 지역별 `qa.csv` (예측 길이 중 라벨이 있는 비율 p_cov, 라벨 길이 중 예측된 비율 r_cov). 대회 자체 타일은 둘 다 약 0.81. |
| 거친 정렬 | `tools/external_align.py` | 예측 확률과 OSM 선의 상관으로 지역(및 이웃 묶음)의 이동량을 찾아 선을 옮기고 타일로 다시 자름 → `Train_coarse.csv`, `shift_field.csv`. |

받은 것(빈 타일 제거 뒤): 아크라 5곳 1,857장, 블랜타이어 1,339장, 마푸투 5곳 1,687장 = **4,883장**. 탄자니아 7곳(다르에스살람 2, 잔지바르 5)은 추출 파일이 늦게 내려와 대기열에서 진행 중.
확인된 문제: 마푸투 Jardim(2017 영상)은 OSM 과 약 19 m 어긋나 있었다(p_cov 0.21). `external_align.py` 로 (−12.9, −13.4) m 를 찾아 옮기니 p_cov 0.66 / r_cov 0.75.
블랜타이어는 영상·정렬은 좋지만 OSM 이 큰길 위주로만 그려져 있다(골목 누락) → p_cov 로 타일을 거른다.

남은 일: ① 전 지역 품질 점검·거친 정렬 ② p_cov 기준으로 타일 선별(라벨이 덜 그려진 타일 제외) ③ 대회 데이터와 같은 방식의 미세 정렬 ④ 폴드 0 에서 앙상블 네 모델 각각으로 효과 확인(GPU 필요) ⑤ 효과 있는 모델만 5폴드 재학습.

## 웨이브 2: 데이터 쪽에서 끌어올리기 (2026-12-01 21:10 준비 상태)

사용자 결정(2026-12-01): 모델링은 보류, **데이터(외부 데이터·증강·합성·직접 만드는 데이터)로 지금 틀리는 곳을 겨냥한다.** 교차점 출력과 가림 증강도 외부 데이터 재학습 때 같이 시험.

### 지금 틀리는 곳 (`tools/hard_types.py`, 그림 `docs/figures/hard_types.png`, 표 `eda/hard_types.csv`)

학습된 모델의 인코더 특징으로 대회 타일을 20개 유형으로 묶고 OOF 오류를 유형별로 셌다(전체: 라벨 길의 19.4% 놓침, 그린 길의 13.4% 에 라벨 없음).

| 유형 | 타일 비중 | 놓친 비율 | 라벨 없는 비율 | 오류 비중 | 모습 |
|---|---|---|---|---|---|
| 12 | 5.7% | 59.8% | 29.3% | 11.4% | 나무 섞인 비탈 주택가의 샛길 |
| 5 | 5.8% | 30.1% | 17.1% | 10.6% | 큰길 옆 건물 사이를 가로지르는 선 |
| 15 | 4.8% | 15.2% | 11.4% | 9.1% | 간선도로·교차로·회전교차로 |
| 6 | 8.1% | 51.0% | 42.4% | 7.8% | 지붕이 빽빽한 밀집 주거지의 골목 |
| 14 | 4.4% | 61.8% | 36.1% | 5.3% | (같은 계열) |
| 8 | 8.7% | 8.8% | 9.9% | 8.8% | 길이 훤히 보이는 주택가 (잘 맞음) |

### 데이터 쪽 수단과 구현

| 수단 | 구현 | 설정 키 |
|---|---|---|
| 외부 데이터 (OAM 드론 영상 + OSM 도로) | `tools/fetch_oam_tiles.py`, `osm_highways.py`, `external_qa.py`, `external_align.py`, `external_merge.py`; 실행 `external/run_queue.sh`, `prepare.sh`, `finalize.sh` | `data.extra`, `data.extra_frac` (매 에폭 = 대회 타일 전부 + 외부 타일 추첨, `hotroad.dataset.MixSampler`) |
| 틀리는 유형을 닮은 외부 타일을 더 자주 | `tools/hard_types.py --ext` → `_merged/Train_weighted.csv` (가중치 0.25~4) | `extra[].csv: Train_weighted.csv` |
| 대회와 비슷한 촘촘함으로 그려진 지역만 | `external_merge.py --style-r` → `Train_style.csv` | `extra[].csv: Train_style.csv` |
| 가림 증강 (길 위에 지붕·나무 조각) | `hotroad.augment.occlude_roads`, 그림 `docs/figures/occlusion_junction.png` | `aug.occlude_prob` |
| 교차점 출력 (셋째 채널) | `hotroad.raster.junction_target`, 후처리 `junction_twigs` | `targets: {kind: junction}`, `PostCfg.junction_channel` |

외부 데이터 2차 대기열(`external/queue2.txt`, 114건): 보(시에라리온, 프리타운 밖) · 몬로비아 · 아크라 · 다르에스살람 · 므완자 · 마푸투 · 베이라 · 부아케 · 응가운데레 · 두알라.
같은 도시 안에서는 타일 하나에 영상 하나만(최신 우선, `taken_<도시>.txt`). 시에라리온 추출 파일은 보 구역만 읽고 지웠다(프리타운 OSM 이 들어 있어서).
라이선스가 적혀 있지 않은 영상(다르에스살람 2015 Ramani Huria 등)은 쓰지 않는다.

### 폴드 0 실험 (`configs/w2/`, `tools/make_w2_configs.py` 가 생성; pod 실행 `pod/sync.sh w2` → `pod/w2_setup.sh` → `pod/w2_queue.sh`)

`x_` = ConvNeXt-tiny: `ext30` `ext30s` `ext30w` `ext50w` `occ` `jct` `all`(ext30w+occ+jct) `all_al`(+정렬 라벨) `ext30w_al`.
큰 모델 셋(`hiera_`, `dinov2_`, `r2_`)은 `ext30w` 와 `all_al` 두 개씩. 기준값은 웨이브 1 의 같은 모델(0.6229 / 0.6301 / 0.6221 / r2 는 폴드 0 캐시로 다시 계산).
4090 한 대 기준 예상: tiny 35분, SAM 2 92분, DINOv2 80분, r2 90분 → 15개 합계 약 14 GPU-시간.
판정: 폴드 0 문맥 점수(`post_ctx_v4`, `lb`), 시드 잡음 ±0.004 를 넘는 것만 채택. 교차점 채널은 `post_ctx_v4_j30/50/70` 으로도 채점.

### 외부 데이터 최종 (2026-12-02 00:26)

두 대기열 완료: 97곳 58,011장(10 GB). 점검·정렬 뒤 병합본 `external/_merged`: **78곳 37,921장**(길 있는 타일 32,304), 대회와 비슷한 촘촘함의 지역만(`Train_style.csv`) 24,153장, 약한 유형 가중치 `Train_weighted.csv`.
제외: OSM 이 성긴 지역(p_cov < 0.6: 몬로비아 `mon_r2_18` 4,335장, 부아케 `bke_r2_02` 1,069장, 베이라 일부 등), 점검이 빠진 `mon_r2_23`(609장, `prepare.sh` 를 다시 돌리면 들어감).
웨이브 2 결과(`docs/LB_CALIBRATION.md`)상 효과는 +0.005 안팎 → "비슷한 지역만 30%" 로 얹는 용도. pod 실험은 2차 병합본(`_merged_v2`, 27,846장)으로 돌렸다.
출처·라이선스 표: `external/_merged/SOURCES.csv` (영상 CC-BY 4.0 / CC BY-SA 4.0, 라벨 OSM ODbL).

## 4090 pod 반납 전 백업 (2026-12-03)
- 위치: `~/대회_data/HOTOSM/runs/pod/w3_*` (약 2.0 GB, 파일 331개, pod와 개수 일치 확인)
- 포함: 웨이브 3 모델 9개의 best.pt·best_val.json·config·log, 폴드 0 예측(val_probs/val_ctx_*.npz), 문턱 스윕(sweep_*.npz, w3_sweep_*.txt), 큐 로그, 결과 요약(w3_results.txt), 코드 사본 1개(w3_code_gpu0)
- 제외: last.pt(학습 마지막 시점 가중치, best.pt로 충분), 중복 코드 사본 4개
