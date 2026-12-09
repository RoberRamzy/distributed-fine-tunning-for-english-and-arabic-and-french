#!/usr/bin/env bash
# Start training on all workers (detached). Follow with scripts/status.sh.
#   bash scripts/04_train.sh smoke
#   bash scripts/04_train.sh full [--resume] [--max-samples 60000 ...any TrainConfig override]
source "$(dirname "$0")/lib.sh"
MODE=${1:-full}; shift || true
CFG=configs/default.json; [ "$MODE" = smoke ] && CFG=configs/smoke.json
start_store
export DFT_RUN_ID="train$(date +%s)"
for ((r = 0; r < NW; r++)); do run_bg "train_$MODE" "$r" "$NW" -m dft.train --config "$CFG" "$@"; done
echo "follow: bash scripts/status.sh $MODE    stop: bash scripts/stop.sh"
[ "$MODE" = smoke ] && wait_bg "train_$MODE" "$NW" && tail -n 3 "$SHARED_ROOT/runs/smoke/dev_log.jsonl"
