#!/usr/bin/env bash
# Train L1-L4 x 3 seeds at the fixed a-priori settings (K=11, mask 0.3, penalty 0.1, 2,000 steps).
# Two queues run side by side: one on the Apple GPU (MPS), one on the CPU (MPS gives no gain from
# a second process; the CPU trains this 0.1M-parameter model about as fast).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/logs
run() {  # device variant seed
  SLOTCOURSE_DEVICE=$1 uv run python -m slotcourse.train --variant "$2" --seed "$3" > "results/logs/train_$2_$3.log" 2>&1
}
( for s in 0 1 2; do run mps L3 $s; done; for s in 0 1 2; do run mps L1 $s; done ) &
( export OMP_NUM_THREADS=4; for s in 0 1 2; do run cpu L4 $s; done; for s in 0 1 2; do run cpu L2 $s; done ) &
wait
echo "all learned runs done"
