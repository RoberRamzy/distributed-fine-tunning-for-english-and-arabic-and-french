"""[workers] Ground-truth labels for the UAE legal / travel retrieval benchmark.

The benchmark gives question/answer pairs with the languages but no document id. Each answer is
matched to a document with char TF-IDF, which only works within one language, so cross-lingual
answers are first translated into the document language with NLLB-200 (600M, fp32 on the K5000).
Every question is also translated into French, adding fr->ar and fr->en query paths.

  rank 0: legal    rank 1: travel    (WORLD_SIZE=1: both)
Output: $SHARED_ROOT/eval_data/labels/{legal,travel}_labels.csv
"""

from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

from .paths import EVAL_DATA

NLLB = "facebook/nllb-200-distilled-600M"
CODE = {"en": "eng_Latn", "ar": "arb_Arab", "fr": "fra_Latn"}
DATASETS = {"legal": ("legal_corpus.parquet", "legal_benchmark.parquet", "law_id"),
            "travel": ("travel_corpus.parquet", "travel_benchmark.parquet", "doc_id")}


def lang_code(value) -> str:
    return "en" if str(value).strip().lower() in {"en", "eng", "english"} else "ar"


def normalize_for_tfidf(text) -> str:
    text = str(text or "").lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^\w\s؀-ۿ]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


class Translator:
    def __init__(self, device: str):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(NLLB)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(NLLB).to(device).float().eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, texts, src: str, tgt: str, batch_size: int = 8):
        texts = list(texts)
        if src == tgt or not texts:
            return texts
        self.tok.src_lang = CODE[src]
        order = np.argsort([-len(t) for t in texts])
        out = [None] * len(texts)
        for i in tqdm(range(0, len(texts), batch_size), desc=f"NLLB {src}->{tgt}", mininterval=30):
            idx = order[i:i + batch_size]
            enc = self.tok([texts[j] for j in idx], return_tensors="pt", padding=True, truncation=True,
                           max_length=400).to(self.device)
            gen = self.model.generate(**enc, forced_bos_token_id=self.tok.convert_tokens_to_ids(CODE[tgt]),
                                      max_new_tokens=512, num_beams=2)
            for j, t in zip(idx, self.tok.batch_decode(gen, skip_special_tokens=True)):
                out[j] = t
        return out


def build(name: str, tr: Translator) -> pd.DataFrame:
    corpus_file, bench_file, id_col = DATASETS[name]
    corpus = pd.read_parquet(EVAL_DATA / "corpora" / corpus_file)
    bench = pd.read_parquet(EVAL_DATA / "benchmarks" / bench_file).reset_index(drop=True)
    corpus["doc_id"] = corpus[id_col].astype(str)
    corpus["doc_lang"] = corpus["language"].map(lang_code)
    bench["query_lang"] = bench["user_language"].map(lang_code)
    bench["doc_lang"] = bench["supporting_document_language"].map(lang_code)

    bench["answer_in_doc_lang"] = bench["answer"]
    for (ql, dl), part in bench.groupby(["query_lang", "doc_lang"]):
        if ql != dl:
            bench.loc[part.index, "answer_in_doc_lang"] = tr(part["answer"].tolist(), ql, dl)
    bench["question_fr"] = None
    for ql, part in bench.groupby("query_lang"):
        bench.loc[part.index, "question_fr"] = tr(part["question"].tolist(), ql, "fr")

    for dl, part in bench.groupby("doc_lang"):
        docs = corpus[corpus["doc_lang"] == dl].reset_index(drop=True)
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=False)
        dm = vec.fit_transform(docs["content"].map(normalize_for_tfidf))
        sims = cosine_similarity(vec.transform(part["answer_in_doc_lang"].map(normalize_for_tfidf)), dm)
        top2 = np.argsort(-sims, axis=1)[:, :2]
        s1 = sims[np.arange(len(part)), top2[:, 0]]
        s2 = sims[np.arange(len(part)), top2[:, 1]]
        bench.loc[part.index, "expected_doc_id"] = docs.loc[top2[:, 0], "doc_id"].to_numpy()
        bench.loc[part.index, "align_score"] = s1
        bench.loc[part.index, "align_margin"] = s1 - s2
    return bench[["question", "question_fr", "answer", "answer_in_doc_lang", "query_lang", "doc_lang",
                  "expected_doc_id", "align_score", "align_margin"]]


def main() -> None:
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    names = list(DATASETS) if world == 1 else [list(DATASETS)[rank]] if rank < len(DATASETS) else []
    if not names:
        return
    out = EVAL_DATA / "labels"
    out.mkdir(parents=True, exist_ok=True)
    tr = Translator("cuda" if torch.cuda.is_available() else "cpu")
    for name in names:
        df = build(name, tr)
        df.to_csv(out / f"{name}_labels.csv", index=False, encoding="utf-8-sig")
        print(df.groupby(["query_lang", "doc_lang"]).agg(n=("expected_doc_id", "size"),
                                                          unique_docs=("expected_doc_id", "nunique")).to_string(), flush=True)


if __name__ == "__main__":
    main()
