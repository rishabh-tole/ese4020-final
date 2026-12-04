#!/usr/bin/env bash
# The frozen scoring run. Run only after PROTOCOL.md, configs/ and src/ are committed.
# Scores every rung (3 seeds; C2 is deterministic given its features) on the fresh held-out test
# set exactly once - evaluate.py refuses to score any (rung, seed) twice and logs each access -
# and on the dev set (the official validation videos seen in the first draft) for comparison.
#
#   scripts/final.sh clustering   # C1, C1R, C2, C3 (CPU)
#   scripts/final.sh learned      # L1-L4 (needs all 12 trained models)
#   scripts/final.sh report       # tables, figures, LaTeX numbers
set -euo pipefail
cd "$(dirname "$0")/.."
STAGE="${1:?usage: $0 clustering|learned|report}"

if [[ -n "$(git status --porcelain -- configs src PROTOCOL.md)" ]]; then
  echo "commit configs/, src/ and PROTOCOL.md before the final run" >&2
  exit 1
fi
mkdir -p results/logs
ev() {  # device split method seed
  local flag=""
  [[ "$2" == "heldout" ]] && flag="--final"
  SLOTCOURSE_DEVICE=$1 uv run python -m slotcourse.evaluate --split "$2" --method "$3" --seed "$4" $flag \
    > "results/logs/eval_$2_$3_$4.log" 2>&1
}

case "$STAGE" in
  clustering)
    export OMP_NUM_THREADS=3
    for split in heldout test; do
      for m in C1 C3 C1R; do for s in 0 1 2; do ev cpu "$split" "$m" "$s"; done; done
      ev cpu "$split" C2 0
    done ;;
  learned)
    for v in L1 L2 L3 L4; do for s in 0 1 2; do
      [[ -f "results/runs/${v}_seed${s}/model.pt" ]] || { echo "missing model ${v}_seed${s}" >&2; exit 1; }
    done; done
    ( for v in L1 L2 L3 L4; do for s in 0 1 2; do ev mps heldout "$v" "$s"; done; done ) &
    ( export OMP_NUM_THREADS=3; for v in L1 L2 L3 L4; do for s in 0 1 2; do ev cpu test "$v" "$s"; done; done ) &
    wait ;;
  report)
    uv run python -m slotcourse.report --split heldout
    uv run python -m slotcourse.report --split test
    uv run python scripts/paper_numbers.py ;;
  *) echo "unknown stage $STAGE" >&2; exit 1 ;;
esac
echo "final $STAGE done"
