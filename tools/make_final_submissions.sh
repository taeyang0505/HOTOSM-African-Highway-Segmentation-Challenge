#!/usr/bin/env bash
# Rebuild the three final submission files from cached test probabilities.
#
#   bash tools/make_final_submissions.sh            # all three
#   bash tools/make_final_submissions.sh A          # only one of A | B | Bsafe
#
# A      sub15: 10-member context ensemble (public LB 0.61543) - the selected final submission
# B      4 all-data models retrained on Kaggle T4, context inference (public LB 0.61407)
# Bsafe  the same 4 models, tile-only inference, no neighbouring test tiles (public LB 0.58579)
#
# Inputs are .npz probability caches (not in the repository, see README "Reproducing").
# Rebuilding on another machine may change a handful of tiles by float rounding (< 1 px).
set -euo pipefail

PY=${PY:-python3}
D=${HOTOSM_DATA:-$HOME/대회_data/HOTOSM}
RUNS=${RUNS:-$D/runs}
OUT=${OUT:-$D/submissions}
ZINDI=$D/zindi
cd "$(dirname "$0")/.."
mkdir -p "$OUT"
which=${1:-all}

FINAL=(x_alrx_all hiera_alrx_all dinov2_b_t_all hiera_orient_all)
final_cache() { echo "$RUNS/final/$1/runs/$1_f-1/$2.npz"; }

if [[ $which == all || $which == A ]]; then
  # 10 context caches averaged with equal weights (see README, "Final submission A"):
  #   C1 R1 H1 H1 A1 V1 S1 J1 (sub14) + DL1 HL1
  # The blend is cached as runs/ens_test_C1R1H1H1A1V1S1J1_DL1HL1.npz; to rebuild it:
  #   $PY -I tools/blend_probs.py --probs C.npz R.npz H0.npz H1.npz A.npz V.npz S.npz J2ch.npz DL.npz HL.npz --out $RUNS/ens_test_C1R1H1H1A1V1S1J1_DL1HL1.npz
  $PY -I tools/make_submission.py --probs "$RUNS/ens_test_C1R1H1H1A1V1S1J1_DL1HL1.npz" --data-dir "$ZINDI" \
      --post configs/post_ctx_v5_ens.yaml --fallback "$RUNS/ens_r1_5f/test_probs_plus_r2f0.npz" \
      --workers 8 --out "$OUT/A_sub15.csv"
fi

CTX=(); TILE=()
for m in "${FINAL[@]}"; do CTX+=("$(final_cache "$m" test_ctx_best)"); TILE+=("$(final_cache "$m" test_probs)"); done

if [[ $which == all || $which == B ]]; then
  # make_submission averages the four caches itself (float); needs about 24 GB of RAM
  $PY -I tools/make_submission.py --probs "${CTX[@]}" --data-dir "$ZINDI" \
      --post configs/post_ctx_v5_ens.yaml --fallback "${TILE[@]}" \
      --workers 4 --out "$OUT/B_kaggle4_ctx.csv"
fi

if [[ $which == all || $which == Bsafe ]]; then
  $PY -I tools/make_submission.py --probs "${TILE[@]}" --data-dir "$ZINDI" \
      --post configs/post_v2.yaml --workers 8 --out "$OUT/Bsafe_kaggle4_tileonly.csv"
fi
