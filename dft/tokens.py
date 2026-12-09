"""Pre-tokenized text store: every unique text is tokenized ONCE on the master.

  data/texts.parquet         tid, text
  tokens/store_ids.npy       int32, all token ids concatenated
  tokens/store_offsets.npy   int64, N+1 offsets
The dual-core worker CPUs then only slice arrays (no tokenization during training).
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np
import pandas as pd
from tqdm import tqdm

from .paths import DATA, TOKENS, BASE_MODEL

EOS_ID = 2  # XLM-R </s>


def build_store(texts: Sequence[str], max_length: int = 256, chunk: int = 20000) -> None:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    TOKENS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"tid": np.arange(len(texts)), "text": list(texts)}).to_parquet(DATA / "texts.parquet")
    lengths, parts = [], []
    for i in tqdm(range(0, len(texts), chunk), desc="tokenize"):
        enc = tok(list(texts[i:i + chunk]), truncation=True, max_length=max_length)["input_ids"]
        for ids in enc:
            parts.append(np.asarray(ids, dtype=np.int32))
            lengths.append(len(ids))
    offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)
    np.save(TOKENS / "store_ids.npy", np.concatenate(parts))
    np.save(TOKENS / "store_offsets.npy", offsets)
    print(f"token store: {len(texts)} texts, {offsets[-1]:,} tokens, mean {offsets[-1] / len(texts):.1f}/text")


class TokenStore:
    def __init__(self):
        self.ids = np.load(TOKENS / "store_ids.npy", mmap_mode="r")
        self.offsets = np.load(TOKENS / "store_offsets.npy")

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def length(self, tids: np.ndarray) -> np.ndarray:
        return self.offsets[np.asarray(tids) + 1] - self.offsets[np.asarray(tids)]

    def get(self, tid: int, max_len: int = 0) -> np.ndarray:
        s = np.array(self.ids[self.offsets[tid]:self.offsets[tid + 1]])
        if max_len and len(s) > max_len:
            s = np.concatenate([s[: max_len - 1], [EOS_ID]]).astype(np.int32)
        return s

    def batch(self, tids, max_len: int = 0) -> List[np.ndarray]:
        return [self.get(int(t), max_len) for t in tids]
