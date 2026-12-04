"""Keep a record of every setting whose estimate beats the best real leaderboard score (docs/CANDIDATES.md).

    python tools/ledger.py --results ~/대회_data/HOTOSM/runs/pod/w1_results.txt

Fold-0 experiments are compared with the fold-0 reference runs (`base`, `base_seed2`) scored the same way; the projected
leaderboard score of a setting is the best real score plus its difference to the reference mean. Nothing is dropped:
settings below the reference stay in the second table so they are not run again by mistake.
"""
from __future__ import annotations

import argparse
import re
from datetime import datetime
from pathlib import Path

# ANCHOR converts fold-0 scores to the leaderboard scale: the reference runs (fold-0 mean 0.6229) are the model of sub06.
ANCHOR = (0.5924, "sub06_ctx_r1x5.csv", "r1 x5 (ConvNeXt-tiny), context inference, flip TTA, post_ctx_v2")
# BEST_REAL is the best score actually obtained; a setting is a candidate when its projected score is above this.
BEST_REAL = (0.60933, "sub09_ens_r1x5_r2x5_sam2_dino_postv4.csv",
             "r1 x5 + r2 x5 + SAM 2 Hiera-B+ (fold 0) + DINOv2 ViT-B (fold 0) at 1:1:2:1, context inference, post_ctx_v4")
BEST_LB = ANCHOR
FIVE_FOLD = [  # (setting, 5-fold estimate under the `lb` profile, what exists)
    ("r1 x5, context, post_ctx_v2 (= sub06)", 0.5935, "submissions/sub06_ctx_r1x5.csv -> leaderboard 0.5924"),
    ("r1 x5, context, post_ctx_v3", 0.5959, "configs/post_ctx_v3.yaml"),
    ("r1 x5, context, post_ctx_v4", 0.5971, "configs/post_ctx_v4.yaml, submissions/sub07_ctx_r1x5_postv4.csv (not submitted)"),
]
REFERENCE = ("base", "base_seed2")
ROW = re.compile(r"^(\S+) (best|last) ctx \| \*\*interior \+ city mix\*\* \| (\d+) \| ([0-9.]+) \| ([0-9.]+) \(([0-9.]+)/([0-9.]+)\) \| ([0-9.]+) \(\d+\) \| ([0-9.]+)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--configs", default=str(Path(__file__).resolve().parents[1] / "configs" / "w1"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "docs" / "CANDIDATES.md"))
    args = ap.parse_args()
    runs = {}
    for line in Path(args.results).expanduser().read_text().splitlines():
        m = ROW.match(line)
        if m:
            runs.setdefault(m.group(1), {})[m.group(2)] = tuple(float(m.group(k)) for k in (4, 5, 8, 9))
    ref = [v[w][0] for k, v in runs.items() if k in REFERENCE for w in v]
    if not ref:
        raise SystemExit("no reference run in the results yet")
    ref_mean = sum(ref) / len(ref)
    spread = max(ref) - min(ref)

    def what(name: str) -> str:
        f = Path(args.configs) / f"{name}.yaml"
        if not f.exists():
            return ""
        first = f.read_text().splitlines()[0].lstrip("# ")
        return first.replace("Differs from w1/base.yaml: ", "").replace("|", "/")

    rows = []
    for name, v in runs.items():
        mean = sum(x[0] for x in v.values()) / len(v)
        best = max(v.values(), key=lambda x: x[0])
        rows.append((mean - ref_mean, name, v, mean, best))
    rows.sort(reverse=True)
    out = [f"# 후보 장부 — 현재 최고 실제 점수 {BEST_REAL[0]:.4f} ({BEST_REAL[1]}) 를 넘는 추정치의 설정은 전부 여기에 남긴다",
           "", f"갱신: {datetime.now():%Y-%m-%d %H:%M}. 1~2절은 `tools/ledger.py` 가 다시 쓴다(직접 고치지 말 것). 3절부터는 손으로 적은 기록이고 그대로 보존된다. "
           "채점 프로필 `lb` (선 F1·TOPO 는 0.25 m/화소 고정, APLS 는 실제 화소 크기).",
           "", f"최고 실제 점수: **{BEST_REAL[0]:.5f}** = {BEST_REAL[2]}. 그 전 최고 {ANCHOR[0]:.4f} ({ANCHOR[1]}) 를 넘겼던 설정도 지우지 않는다. "
           f"폴드 0 점수의 환산 기준은 계속 {ANCHOR[1]} (폴드 0 기준 평균 ↔ {ANCHOR[0]:.4f}) 이다.",
           "", "## 1. 5폴드 전체로 잰 설정 (리더보드와 직접 비교 가능)", "",
           "| 설정 | 5폴드 추정 | 최고 실제 점수 대비 | 산출물 |", "|---|---|---|---|"]
    for name, est, note in FIVE_FOLD:
        out.append(f"| {name} | {est:.4f} | {est - FIVE_FOLD[0][1]:+.4f} (같은 방식 추정치 기준) | {note} |")
    out += ["", "## 2. 폴드 0 실험 (RunPod, 문맥 추론 + `post_ctx_v3`, 테스트 조건 1,025장)", "",
            f"기준 = `base`, `base_seed2` 의 최고·마지막 체크포인트 평균 **{ref_mean:.4f}** (네 값의 범위 {spread:.4f} → 이보다 작은 차이는 잡음).",
            f"예상 리더보드 = {BEST_LB[0]:.4f} + (설정 평균 − 기준 평균). 폴드 하나짜리 추정이라 ±0.005 는 구분되지 않는다.", "",
            "### 2-1. 기준보다 높은 설정 (버리지 않는다: 설정 파일 `configs/w1/<이름>.yaml`, 가중치·검증 캐시는 `runs/pod/`)", "",
            "| 이름 | 바꾼 것 | 최고 체크포인트 (F1 / APLS / TOPO) | 마지막 | 기준 대비 | 예상 리더보드 |", "|---|---|---|---|---|---|"]
    def fmt(x):
        return f"{x[0]:.4f} ({x[1]:.3f} / {x[2]:.3f} / {x[3]:.3f})" if x else "–"
    below = []
    for delta, name, v, mean, best in rows:
        line = f"| `{name}` | {what(name)} | {fmt(v.get('best'))} | {fmt(v.get('last'))} | {delta:+.4f} | {BEST_LB[0] + delta:.4f} |"
        (out if delta > 0 and name not in REFERENCE else below).append(line)
    out += ["", "### 2-2. 기준 이하 (다시 돌리지 않도록 기록)", "",
            "| 이름 | 바꾼 것 | 최고 체크포인트 (F1 / APLS / TOPO) | 마지막 | 기준 대비 | 예상 리더보드 |", "|---|---|---|---|---|---|"] + below
    old = Path(args.out).read_text(encoding="utf-8") if Path(args.out).is_file() else ""
    cut = old.find("\n## 3.")
    tail = old[cut:] if cut >= 0 else ""                  # hand-written sections (3 onwards) are kept as they are
    Path(args.out).write_text("\n".join(out) + "\n" + tail, encoding="utf-8")
    print(f"{len(rows)} runs, reference {ref_mean:.4f}, {sum(1 for r in rows if r[0] > 0 and r[1] not in REFERENCE)} above it -> {args.out}")


if __name__ == "__main__":
    main()
