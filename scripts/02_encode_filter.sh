#!/usr/bin/env bash
# WORKERS encode all texts with the frozen base model (resumable), then the MASTER applies the
# cosine filter and writes train.parquet + teacher_en.npy.  ~1.5-2 h for ~510k texts on 2 x K5000.
source "$(dirname "$0")/lib.sh"
for ((r = 0; r < NW; r++)); do run_bg encode "$r" "$NW" -m dft.encode_shards --batch-size 32; done
wait_bg encode "$NW"
master_py -m dft.finalize_data
