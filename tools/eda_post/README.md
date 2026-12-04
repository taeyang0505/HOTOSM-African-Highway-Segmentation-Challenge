# 후보정 가능성 측정 스크립트 (2026-12-01)

`docs/LB_CALIBRATION.md` 의 "후보정으로 더 얻을 수 있는가" 절에 쓴 숫자를 낸 일회성 분석 스크립트. 경로가 코드에 박혀 있다(`~/대회_data/HOTOSM`).
먼저 `tools/exp_junction_nodes.py --cache <lines.pkl>` 와 `tools/exp_pieces.py --cache <pieces.pkl>` 로 캐시를 만든 뒤 그 경로를 첫 인자로 준다.

| 스크립트 | 첫 인자 | 재는 것 | 결과 파일 (`~/대회_data/HOTOSM/eda/oof/`) |
|---|---|---|---|
| `side_evidence.py` | lines.pkl (환경변수 `R0`, `R1` = 옆으로 보는 구간, px) | 놓친 교차점 자리에 곁길 확률 흔적이 있는가 | – |
| `calib_branch.py` | lines.pkl | 확률 구간별 실제 라벨 비율, 놓친 교차점의 곁길 길이 | `calibration_branches.txt` |
| `apls_budget.py` | lines.pkl | APLS 손실의 타일 종류별 분해 | `apls_budget.txt` |
| `presence_quality.py` | lines.pkl (`apls_budget.py` 다음에) | 타일 단위 "길 있음/없음" 판단의 구분력 | `presence_quality.txt` |
| `missed_trace.py` | – | 놓친 라벨 화소 근처의 최대 확률 분포(단일 모델, 앙상블) | `missed_trace.txt` |
| `model_vs_label_offset.py` | – | 모델끼리의 선 거리 vs 모델–라벨 거리 | `model_vs_label_offset.txt` |
| `false_lines.py` | pieces.pkl | 그린 선 중 라벨 없는 것을 골라낼 수 있는가 | `false_lines.txt` |
