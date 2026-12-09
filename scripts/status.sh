#!/usr/bin/env bash
# bash scripts/status.sh [full|smoke]  -> GPU state, last training/dev lines, ETA
source "$(dirname "$0")/lib.sh"
MODE=${1:-full}
RUN=$( [ "$MODE" = smoke ] && echo smoke || echo bge-m3-ar-en-fr-news-cluster )
for ((r = 0; r < NW; r++)); do
  echo "== worker $r (${WORKERS[$r]})"
  ssh -o BatchMode=yes "$SSH_USER@${WORKERS[$r]}" \
    "nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader" || true
  tail -n 2 "$LOGS/train_${MODE}_r${r}.log" 2>/dev/null | cut -c1-200
done
echo "== last steps";  tail -n 3 "$SHARED_ROOT/runs/$RUN/train_log.jsonl" 2>/dev/null
echo "== dev checks";  tail -n 5 "$SHARED_ROOT/runs/$RUN/dev_log.jsonl" 2>/dev/null
