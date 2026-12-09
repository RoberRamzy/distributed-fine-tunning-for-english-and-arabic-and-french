"""[master] FAST PATH: reuse the data already built on the laptop instead of steps 01-02.

Copy these files from the laptop's `fine tune/data/` into one folder reachable from the master
(e.g. scp them to $SHARED_ROOT/laptop_data/):
  train.parquet  teacher_en.npy  dev_news.jsonl  test_news.jsonl  test_egyptian.jsonl  stats.json
then:  python -m dft.import_laptop --src $SHARED_ROOT/laptop_data

The teacher vectors were made with the same frozen base model (fp16 on the laptop; the
difference to fp32 is ~1e-3 in cosine, irrelevant for training).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import DATA, ensure_dirs
from .tokens import build_store


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    args = ap.parse_args()
    ensure_dirs()
    for f in ("teacher_en.npy", "dev_news.jsonl", "test_news.jsonl", "test_egyptian.jsonl", "stats.json"):
        shutil.copy2(args.src / f, DATA / f)
    df = pd.read_parquet(args.src / "train.parquet")
    texts = pd.unique(pd.concat([df["anchor"], df["positive"]]))
    tid = {t: i for i, t in enumerate(texts)}
    build_store(list(texts), max_length=256)
    lab = np.array(df["label"].tolist(), dtype=np.int64)
    out = pd.DataFrame({
        "a_tid": df["anchor"].map(tid).astype(np.int64), "p_tid": df["positive"].map(tid).astype(np.int64),
        "label_a": lab[:, 0], "label_p": lab[:, 1],
        "source": df["source"], "a_lang": df["a_lang"], "p_lang": df["p_lang"], "base_cos": df["base_cos"],
    })
    out.to_parquet(DATA / "train.parquet")
    print(f"imported {len(out)} training pairs; teacher {np.load(DATA / 'teacher_en.npy', mmap_mode='r').shape}")


if __name__ == "__main__":
    main()
