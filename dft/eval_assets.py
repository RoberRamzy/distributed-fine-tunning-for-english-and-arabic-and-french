"""[master] Download everything the evaluation needs into $SHARED_ROOT/eval_data and $HF_HOME.

  ntrex/{en,ar,fr}.txt              NTREX-128 news test set (davidstap/NTREX)
  corpora/*.parquet                 UAE legal + travel corpora      } "The Cross-Lingual Cost" benchmark,
  benchmarks/*.parquet              question/answer benchmarks      } github.com/chenamiraz/cross-lingual-cost
  sentences.json                    10 paragraphs x ar/en/fr (assets/sentences.json in this repo)
  + facebook/nllb-200-distilled-600M in $HF_HOME (used by dft.fix_labels on the workers)
"""

from __future__ import annotations

import shutil
from pathlib import Path

import requests
from huggingface_hub import snapshot_download

from .data_prep import download_ntrex
from .paths import EVAL_DATA, ensure_dirs

CLC = "https://raw.githubusercontent.com/chenamiraz/cross-lingual-cost/main"
FILES = {"corpora": ["legal_corpus.parquet", "travel_corpus.parquet"],
         "benchmarks": ["legal_benchmark.parquet", "travel_benchmark.parquet"]}
NLLB = "facebook/nllb-200-distilled-600M"


def main() -> None:
    ensure_dirs()
    download_ntrex()
    for folder, names in FILES.items():
        (EVAL_DATA / folder).mkdir(parents=True, exist_ok=True)
        for name in names:
            r = requests.get(f"{CLC}/{folder}/{name}", timeout=120)
            r.raise_for_status()
            (EVAL_DATA / folder / name).write_bytes(r.content)
            print(f"{folder}/{name}: {len(r.content) / 1e6:.1f} MB")
    shutil.copy(Path(__file__).resolve().parents[1] / "assets" / "sentences.json", EVAL_DATA / "sentences.json")
    print("NLLB:", snapshot_download(NLLB, allow_patterns=["*.json", "*.model", "pytorch_model.bin"]))


if __name__ == "__main__":
    main()
