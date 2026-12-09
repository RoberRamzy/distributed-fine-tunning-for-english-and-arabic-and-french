#!/usr/bin/env bash
# Merge the LoRA (on the master, CPU) and evaluate the base model and the fine-tuned model on the
# workers (suites are split between the 2 workers).
#   bash scripts/05_export_eval.sh [run_name] [--skip-base]
source "$(dirname "$0")/lib.sh"
RUN=${1:-bge-m3-ar-en-fr-news-cluster}
master_py -m dft.merge_export --run "$RUN"
TAGS="base:base new:$SHARED_ROOT/runs/$RUN/merged"
[ "${2:-}" = "--skip-base" ] && TAGS="new:$SHARED_ROOT/runs/$RUN/merged"
for spec in $TAGS; do
  tag=${spec%%:*}; model=${spec#*:}
  for ((r = 0; r < NW; r++)); do run_bg "eval_$tag" "$r" "$NW" -m dft.evaluate --model "$model" --tag "$tag"; done
  wait_bg "eval_$tag" "$NW"
done
echo "next: bash scripts/06_report.sh"
