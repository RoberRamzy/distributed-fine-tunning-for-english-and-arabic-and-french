"""[master] Tokenize every unique text of raw_pairs.parquet (anchor, positive and English teacher texts)."""

from __future__ import annotations

import pandas as pd

from .paths import DATA
from .tokens import build_store


def main() -> None:
    df = pd.read_parquet(DATA / "raw_pairs.parquet")
    texts = pd.unique(pd.concat([df["anchor"], df["positive"], df["a_en"].dropna(), df["p_en"].dropna()]))
    print(f"{len(df)} pairs -> {len(texts)} unique texts")
    build_store(list(texts), max_length=256)


if __name__ == "__main__":
    main()
