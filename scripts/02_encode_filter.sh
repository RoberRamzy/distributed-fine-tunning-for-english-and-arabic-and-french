#!/usr/bin/env bash
# WORKERS: (1) encode all texts with the frozen base model (resumable, ~1.5-2 h for ~510k texts),
#          (2) build the legal/travel retrieval labels with NLLB (rank 0 legal, rank 1 travel).
# MASTER:  cosine filter -> train.parquet + teacher_en.npy
source "$(dirname "$0")/lib.sh"
for ((r = 0; r < NW; r++)); do run_bg encode "$r" "$NW" -m dft.encode_shards --batch-size 32; done
wait_bg encode "$NW"
for ((r = 0; r < NW; r++)); do run_bg labels "$r" "$NW" -m dft.fix_labels; done
wait_bg labels "$NW"
master_py -m dft.finalize_data
