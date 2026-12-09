"""All shared state lives under SHARED_ROOT (an NFS export from the master, same path on every node)."""

from __future__ import annotations

import os
from pathlib import Path

SHARED_ROOT = Path(os.environ.get("SHARED_ROOT", "/srv/ft"))

DATA = SHARED_ROOT / "data"            # raw_pairs.parquet, train.parquet, teacher_en.npy, dev/test jsonl
RAW = DATA / "raw"                     # streamed mMARCO prefixes etc.
TOKENS = SHARED_ROOT / "tokens"        # pre-tokenized texts (ids.npy + offsets.npy)
EMB = SHARED_ROOT / "emb_shards"       # base-model embeddings written by encode_shards.py
EVAL_DATA = SHARED_ROOT / "eval_data"  # corpora/, benchmarks/, labels/, sentences.json, old_lora/
RUNS = SHARED_ROOT / "runs"            # one folder per training run (checkpoints, logs, merged model)
RESULTS = SHARED_ROOT / "results"      # evaluation csvs + REPORT.md
LOGS = SHARED_ROOT / "logs"            # stdout of every launched process

BASE_MODEL = os.environ.get("BASE_MODEL", "BAAI/bge-m3")


def ensure_dirs() -> None:
    for p in (DATA, RAW, TOKENS, EMB, EVAL_DATA, RUNS, RESULTS, LOGS):
        p.mkdir(parents=True, exist_ok=True)
