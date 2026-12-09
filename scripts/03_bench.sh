#!/usr/bin/env bash
# Time 3 real distributed training steps and print hours per dataset size.
#   bash scripts/03_bench.sh [mini_batch_size=8]
source "$(dirname "$0")/lib.sh"
start_store
export DFT_RUN_ID="bench$(date +%s)"
for ((r = 0; r < NW; r++)); do
  run_bg bench "$r" "$NW" -m dft.train --config configs/default.json --run-name bench \
    --mini-batch-size "${1:-8}" --bench-steps 3
done
wait_bg bench "$NW"
grep -h "BENCH\|peak_vram" "$LOGS/bench_r0.log" | tail -n 4
