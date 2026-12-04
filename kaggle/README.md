# Kaggle 무료 GPU에서 학습하기

Kaggle 계정 로그인과 업로드는 직접 해야 한다(비공개 데이터셋으로 올릴 것).

1. **코드 묶음 만들기** (Mac에서):
   ```bash
   bash kaggle/make_bundle.sh
   ```
   `~/대회_data/HOTOSM/kaggle/hotroad_code.zip` 이 생긴다(코드 + 설정 + 공간 폴드 파일).
2. **Kaggle 데이터셋 2개 생성**(둘 다 Private):
   - `hotosm-data`: `HOTOSM_Train(2).zip`, `HOTOSM_Test(2).zip` 을 그대로 업로드(Kaggle이 풀어 준다)
   - `hotroad-code`: 위의 `hotroad_code.zip`
3. **노트북 생성** → Accelerator: GPU T4 x2 (또는 P100), Internet: On(사전학습 가중치 다운로드용) → 두 데이터셋 추가.
4. 셀 하나에 `kaggle/kaggle_cell.py` 내용을 붙여 넣고 실행. `FOLDS`, `CFG` 만 바꾸면 된다.
5. 끝나면 `/kaggle/working/runs/<이름>/` 의 `best.pt`, `val_probs.npz`, `test_probs.npz` 를 내려받아
   `~/대회_data/HOTOSM/runs/` 아래에 둔다. 후처리 조정과 제출 파일 생성은 Mac에서 한다.

규정 메모: Kaggle 무료 GPU는 "누구나 쓸 수 있는 도구"에 해당한다(카드 불필요). 사전학습 가중치는 timm 공개본(Apache-2.0)만 쓴다.
세션 한도는 12시간, 주당 GPU 약 30시간이다. ConvNeXt-tiny 30 에폭 1폴드는 T4에서 1시간 안팎으로 예상한다(미측정).
