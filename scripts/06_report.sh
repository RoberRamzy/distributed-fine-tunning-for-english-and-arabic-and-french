#!/usr/bin/env bash
# MASTER: re-scored travel check + before/after tables + charts -> $SHARED_ROOT/results/REPORT.md
source "$(dirname "$0")/lib.sh"
master_py -m dft.rescore_travel --tags base old_lora new
master_py -m dft.report --tags base old_lora new "$@"
