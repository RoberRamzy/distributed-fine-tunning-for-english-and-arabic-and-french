"""[workers] Evaluate one model; the suites are split over the workers (RANK / WORLD_SIZE env).

  rank 0: news (+ mixed), ntrex, egyptian, sentences      rank 1: retrieval (legal + travel)
  with WORLD_SIZE=1 one worker runs everything.

  RANK=0 WORLD_SIZE=2 python -m dft.evaluate --model base     --tag base
  RANK=0 WORLD_SIZE=2 python -m dft.evaluate --model old_lora --tag old_lora
  RANK=0 WORLD_SIZE=2 python -m dft.evaluate --model $SHARED_ROOT/runs/<run>/merged --tag new
Output: $SHARED_ROOT/results/<tag>/*.csv (same files/columns as the laptop's fine tune/evaluate.py).
Port of fine tune/evaluate.py on the plain-torch encoder (no sentence-transformers).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data_prep import read_jsonl
from .lora import load_peft_adapter
from .metrics import all_pairs_bitext, mixed_pool_metrics
from .model import encode_texts, load_encoder, load_tokenizer
from .paths import BASE_MODEL, DATA, EVAL_DATA, RESULTS

CHUNK_WORDS, CHUNK_OVERLAP, TOP_KS = 120, 20, (1, 5, 10)


class Encoder:
    def __init__(self, spec: str, max_len: int, device: str):
        self.device, self.max_len = device, max_len
        if spec == "base":
            self.model, self.tok = load_encoder(BASE_MODEL, device), load_tokenizer(BASE_MODEL)
        elif spec == "old_lora":
            self.model, self.tok = load_encoder(BASE_MODEL, device), load_tokenizer(BASE_MODEL)
            load_peft_adapter(self.model, EVAL_DATA / "old_lora")
        else:
            self.model, self.tok = load_encoder(spec, device), load_tokenizer(spec)
        self.model.eval()

    def __call__(self, texts, batch_size: int = 16) -> np.ndarray:
        return encode_texts(self.model, self.tok, list(texts), self.max_len, batch_size, self.device)


def news(enc, out: Path) -> None:
    rows = read_jsonl(DATA / "test_news.jsonl")
    embs = {l: enc([r[l] for r in rows]) for l in ("ar", "en", "fr")}
    all_pairs_bitext(embs, "news_paragraphs").to_csv(out / "news.csv", index=False)
    mixed_pool_metrics(embs, "news_paragraphs_mixed").to_csv(out / "mixed.csv", index=False)


def ntrex(enc, out: Path) -> None:
    lines = {l: (EVAL_DATA / "ntrex" / f"{l}.txt").read_text(encoding="utf-8").splitlines() for l in ("en", "ar", "fr")}
    n = min(len(v) for v in lines.values())
    embs = {l: enc(v[:n]) for l, v in lines.items()}
    all_pairs_bitext(embs, "ntrex128").to_csv(out / "ntrex.csv", index=False)


def egyptian(enc, out: Path) -> None:
    rows = read_jsonl(DATA / "test_egyptian.jsonl")
    embs = {l: enc([r[l] for r in rows]) for l in ("arz", "en")}
    all_pairs_bitext(embs, "egyptian_test").to_csv(out / "egyptian.csv", index=False)


def sentences(enc, out: Path) -> None:
    items = json.loads((EVAL_DATA / "sentences.json").read_text(encoding="utf-8"))["sentences"]
    embs = {l: enc([it[l] for it in items]) for l in ("ar", "en", "fr")}
    all_pairs_bitext(embs, "sentences_json").to_csv(out / "sentences.csv", index=False)


def lang_code(value) -> str:
    return "en" if str(value).strip().lower() in {"en", "eng", "english"} else "ar"


def build_chunks(corpus: pd.DataFrame, id_col: str) -> pd.DataFrame:
    rows = []
    for _, r in corpus.iterrows():
        title = str(r.get("title") or r.get("country") or "").strip()
        sections = [s.strip() for s in re.split(r"\n(?=##+\s)", str(r["content"] or "")) if s.strip()] or [str(r["content"])]
        for section in sections:
            words = section.split()
            for start in range(0, max(1, len(words)), CHUNK_WORDS - CHUNK_OVERLAP):
                window = words[start:start + CHUNK_WORDS]
                if len(window) >= 20 or (start == 0 and window):
                    rows.append({"doc_id": str(r[id_col]), "doc_lang": lang_code(r["language"]),
                                 "text": f"{title}\n{' '.join(window)}" if title else " ".join(window)})
                if start + CHUNK_WORDS >= len(words):
                    break
    return pd.DataFrame(rows)


def rank_docs(q: np.ndarray, c: np.ndarray, chunks: pd.DataFrame, k: int = 10):
    doc_codes, uniques = pd.factorize(chunks["doc_id"])
    rankings = []
    for i in range(0, len(q), 256):
        order = np.argsort(-(q[i:i + 256] @ c.T), axis=1)[:, :400]
        for row in order:
            seen, ranked = set(), []
            for idx in row:
                d = doc_codes[idx]
                if d not in seen:
                    seen.add(d)
                    ranked.append(d)
                    if len(ranked) == k:
                        break
            rankings.append(ranked)
    return rankings, uniques


def retrieval(enc, out: Path) -> None:
    configs = {"legal": ("legal_corpus.parquet", "law_id"), "travel": ("travel_corpus.parquet", "doc_id")}
    summaries = []
    for name, (corpus_file, id_col) in configs.items():
        labels = pd.read_csv(EVAL_DATA / "labels" / f"{name}_labels.csv", dtype={"expected_doc_id": str})
        corpus = pd.read_parquet(EVAL_DATA / "corpora" / corpus_file)
        chunks = build_chunks(corpus, id_col)
        doc_lang = dict(zip(corpus[id_col].astype(str), corpus["language"].map(lang_code)))
        print(f"{name}: {len(chunks)} chunks, {len(labels)} queries", flush=True)
        c = enc(chunks["text"].tolist())
        queries = pd.concat([labels.assign(query=labels["question"], qlang=labels["query_lang"]),
                             labels.assign(query=labels["question_fr"], qlang="fr")], ignore_index=True)
        q = enc(queries["query"].astype(str).tolist())
        rankings, uniques = rank_docs(q, c, chunks)
        rows = []
        for (_, r), ranked in zip(queries.iterrows(), rankings):
            ids = [uniques[d] for d in ranked]
            rank = ids.index(r["expected_doc_id"]) + 1 if r["expected_doc_id"] in ids else math.inf
            rec = {"dataset": name, "query_lang": r["qlang"], "doc_lang": r["doc_lang"],
                   "question": r["query"], "expected_doc_id": r["expected_doc_id"], "top10": "|".join(ids),
                   "mrr_at_10": 0.0 if rank == math.inf else 1.0 / rank,
                   "same_lang_docs_top10": np.mean([doc_lang[i] == r["qlang"] for i in ids]) if r["qlang"] != "fr" else np.nan}
            for k in TOP_KS:
                rec[f"hit_at_{k}"] = float(rank <= k)
            rows.append(rec)
        res = pd.DataFrame(rows)
        res.to_csv(out / f"retrieval_{name}_per_query.csv", index=False)
        agg = res.groupby(["dataset", "query_lang", "doc_lang"]).agg(
            n=("mrr_at_10", "size"), hit_at_1=("hit_at_1", "mean"), hit_at_5=("hit_at_5", "mean"),
            hit_at_10=("hit_at_10", "mean"), mrr_at_10=("mrr_at_10", "mean"),
            same_lang_docs_top10=("same_lang_docs_top10", "mean")).reset_index()
        pct = ["hit_at_1", "hit_at_5", "hit_at_10", "mrr_at_10", "same_lang_docs_top10"]
        agg[pct] = agg[pct] * 100
        summaries.append(agg)
    pd.concat(summaries).to_csv(out / "retrieval.csv", index=False)


SUITES = {"news": news, "ntrex": ntrex, "egyptian": egyptian, "sentences": sentences, "retrieval": retrieval}
SPLIT = {1: [list(SUITES)], 2: [["news", "ntrex", "egyptian", "sentences"], ["retrieval"]]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="'base', 'old_lora' or a merged model folder")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--suites", default=None, help="comma list; default = this rank's share")
    ap.add_argument("--max-seq-length", type=int, default=512)
    args = ap.parse_args()
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    suites = args.suites.split(",") if args.suites else SPLIT[min(world, 2)][rank] if rank < 2 else []
    if not suites:
        return
    out = RESULTS / args.tag
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = Encoder(args.model, args.max_seq_length, device)
    timings = {}
    for s in suites:
        t0 = time.time()
        print(f"=== {s} ===", flush=True)
        SUITES[s](enc, out)
        timings[s] = round(time.time() - t0, 1)
    (out / f"meta_rank{rank}.json").write_text(json.dumps({"model": args.model, "suites": timings,
                                                           "device": device}, indent=2))
    print(f"rank {rank} done: {timings}", flush=True)


if __name__ == "__main__":
    main()
