#!/usr/bin/env bash
# Rebalanced second half of train_learned.sh: the CPU queue was ~3x slower than MPS under thermal
# throttling, so the CPU finishes only L4 and the three L2 runs move to the MPS queue.
set -euo pipefail
cd "$(dirname "$0")/.."
waitpid() { while kill -0 "$1" 2>/dev/null; do sleep 5; done; }
run() { SLOTCOURSE_DEVICE=$1 uv run python -m slotcourse.train --variant "$2" --seed "$3" > "results/logs/train_$2_$3.log" 2>&1; }
( waitpid 89981; OMP_NUM_THREADS=4 run cpu L4 2 ) &
( waitpid 87624; for s in 0 1 2; do run mps L2 $s; done ) &
wait
echo "all learned runs done"
