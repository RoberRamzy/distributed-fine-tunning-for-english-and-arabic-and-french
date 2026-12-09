"""[master, CPU] Download the parallel corpora and build the raw training pairs + held-out sets.

Port of `fine tune/build_training_data.py` (collection part only, logic unchanged).
The GPU part (cosine filter + teacher vectors) runs on the workers: see encode_shards.py / finalize_data.py.

Writes to $SHARED_ROOT/data/:
  raw_pairs.parquet   source, a_lang, anchor, p_lang, positive, a_en, p_en
  dev_news.jsonl / test_news.jsonl / test_egyptian.jsonl / stats.json
and downloads NTREX-128 (eval only) to $SHARED_ROOT/eval_data/ntrex/.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from huggingface_hub import hf_hub_download, hf_hub_url
from tqdm import tqdm

from .paths import DATA as DATA_DIR, EVAL_DATA, RAW as RAW_DIR, ensure_dirs

SEED = 42


def norm_text(text) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


rng = random.Random(SEED)

# Target number of pairs per source (before the cosine filter).
TARGETS = {
    "nc_ar_en": 45_000,      # news-commentary, paragraph level
    "nc_ar_fr": 35_000,      # news-commentary, paragraph level
    "nc_en_fr": 20_000,      # news-commentary, sentences grouped into paragraphs
    "gv_en_ar": 25_000,      # global voices, sentences grouped 1-4
    "gv_en_fr": 25_000,
    "un_ar_en": 12_000,      # UN parallel corpus
    "un_ar_fr": 12_000,
    "un_en_fr": 8_000,
    "talks_en_ar": 18_000,   # TED talks
    "talks_en_fr": 12_000,
    "mmarco": 25_000,        # cross-lingual query -> passage
    "egyptian": 12_000,      # Egyptian Arabic <-> English
}
HOLDOUT_FRACTION = 0.10      # tail of news-commentary files, never trained on
N_DEV, N_TEST = 1_000, 2_000
MIN_COS_PARALLEL = 0.40      # drop probably-misaligned translation pairs
MIN_COS_MMARCO = 0.20
MMARCO_MAX_PID = 800_000     # only stream the first passages of each collection


def wc(text: str) -> int:
    return len(str(text).split())


def ok_pair(a: str, b: str, min_words: int = 3, max_words: int = 220, max_ratio: float = 3.0) -> bool:
    la, lb = wc(a), wc(b)
    if min(la, lb) < min_words or max(la, lb) > max_words:
        return False
    return max(la, lb) / max(1, min(la, lb)) <= max_ratio


def pair(source: str, a_lang: str, a: str, p_lang: str, p: str, a_en: str | None, p_en: str | None) -> dict:
    # randomise which side is the anchor; the loss is symmetric anyway
    if rng.random() < 0.5:
        a_lang, a, p_lang, p, a_en, p_en = p_lang, p, a_lang, a, p_en, a_en
    return {"source": source, "a_lang": a_lang, "anchor": a.strip(), "p_lang": p_lang,
            "positive": p.strip(), "a_en": a_en, "p_en": p_en}


# --------------------------------------------------------------------------
# Loaders
# --------------------------------------------------------------------------

def load_opus(repo: str, cfg: str, filename: str = "train-00000-of-00001.parquet") -> pd.DataFrame:
    df = pd.read_parquet(hf_hub_download(repo, f"{cfg}/{filename}", repo_type="dataset"))
    if "translation" in df.columns:
        df = pd.json_normalize(df["translation"])
    return df.reset_index(drop=True)


def load_st_parallel(name: str, cfg: str) -> pd.DataFrame:
    return pd.read_parquet(hf_hub_download(f"sentence-transformers/{name}", f"{cfg}/train-00000-of-00001.parquet",
                                           repo_type="dataset")).reset_index(drop=True)


def group_consecutive(df: pd.DataFrame, c1: str, c2: str, max_group: int) -> list[tuple[str, str]]:
    """Join runs of consecutive aligned sentences into paragraph-sized chunks."""
    out, i, n = [], 0, len(df)
    a, b = df[c1].astype(str).tolist(), df[c2].astype(str).tolist()
    while i < n:
        k = rng.randint(1, max_group)
        ga, gb = " ".join(a[i:i + k]), " ".join(b[i:i + k])
        out.append((ga, gb))
        i += k
    return out


def stream_lines(url: str, max_bytes: int | None = None):
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        read = 0
        buf = b""
        for chunk in r.iter_content(chunk_size=1 << 20):
            read += len(chunk)
            buf += chunk
            *lines, buf = buf.split(b"\n")
            for line in lines:
                yield line.decode("utf-8", errors="replace")
            if max_bytes and read >= max_bytes:
                return


def mmarco_prefix_collection(lang: str) -> dict[int, str]:
    cache = RAW_DIR / f"mmarco_{lang}_prefix.tsv"
    if not cache.exists():
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        url = hf_hub_url("unicamp-dl/mmarco", f"data/google/collections/{lang}_collection.tsv", repo_type="dataset")
        with open(cache, "w", encoding="utf-8") as f:
            for line in tqdm(stream_lines(url), desc=f"mMARCO {lang} collection (prefix)", unit=" lines"):
                pid, _, text = line.partition("\t")
                if not pid.isdigit():
                    continue
                if int(pid) >= MMARCO_MAX_PID:
                    break
                f.write(line + "\n")
    out = {}
    with open(cache, encoding="utf-8") as f:
        for line in f:
            pid, _, text = line.rstrip("\n").partition("\t")
            out[int(pid)] = text
    return out


def mmarco_queries(lang: str) -> dict[int, str]:
    p = hf_hub_download("unicamp-dl/mmarco", f"data/google/queries/train/{lang}_queries.train.tsv", repo_type="dataset")
    out = {}
    with open(p, encoding="utf-8") as f:
        for line in f:
            qid, _, text = line.rstrip("\n").partition("\t")
            if qid.isdigit():
                out[int(qid)] = text
    return out


def mmarco_pairs(n_target: int) -> list[dict]:
    cache = RAW_DIR / "mmarco_qp.json"
    if cache.exists():
        qp = json.loads(cache.read_text())
    else:
        url = hf_hub_url("unicamp-dl/mmarco", "data/triples.train.ids.small.tsv", repo_type="dataset")
        seen, qp = set(), []
        for line in tqdm(stream_lines(url, max_bytes=400 << 20), desc="mMARCO triples", unit=" lines"):
            parts = line.split("\t")
            if len(parts) < 2 or not parts[0].isdigit() or not parts[1].isdigit():
                continue
            qid, pid = int(parts[0]), int(parts[1])
            if pid < MMARCO_MAX_PID and qid not in seen:
                seen.add(qid)
                qp.append([qid, pid])
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(qp))
    print(f"mMARCO: {len(qp)} (query, positive) pairs with pid < {MMARCO_MAX_PID}")

    names = {"en": "english", "ar": "arabic", "fr": "french"}
    queries = {l: mmarco_queries(n) for l, n in names.items()}
    colls = {l: mmarco_prefix_collection(n) for l, n in names.items()}
    combos = [(q, p) for q in names for p in names]
    weights = [0.25 / 3 if q == p else 0.75 / 6 for q, p in combos]  # 75% cross-lingual

    rng.shuffle(qp)
    out = []
    for qid, pid in qp:
        if len(out) >= n_target:
            break
        if any(qid not in queries[l] or pid not in colls[l] for l in names):
            continue
        ql, pl = rng.choices(combos, weights)[0]
        q, p = queries[ql][qid], colls[pl][pid]
        if wc(p) < 10 or wc(q) < 2:
            continue
        # not randomised: the query stays the anchor
        out.append({"source": "mmarco", "a_lang": ql, "anchor": q, "p_lang": pl, "positive": p,
                    "a_en": queries["en"][qid], "p_en": colls["en"][pid]})
    return out


def sample(rows: list, n: int) -> list:
    rows = list(rows)
    rng.shuffle(rows)
    return rows[:n]


# --------------------------------------------------------------------------
# Collection
# --------------------------------------------------------------------------

def collect() -> tuple[pd.DataFrame, list[dict], list[dict], list[dict]]:
    stats = {}
    pairs: list[dict] = []

    # ---- news-commentary (paragraph-aligned for ar-en / ar-fr) ----
    nc_ar_en = load_opus("Helsinki-NLP/news_commentary", "ar-en")
    nc_ar_fr = load_opus("Helsinki-NLP/news_commentary", "ar-fr")
    nc_en_fr = load_opus("Helsinki-NLP/news_commentary", "en-fr")

    def split_tail(df):
        cut = int(len(df) * (1 - HOLDOUT_FRACTION))
        return df.iloc[:cut], df.iloc[cut:]

    ae_train, ae_tail = split_tail(nc_ar_en)
    af_train, af_tail = split_tail(nc_ar_fr)
    ef_train, _ = split_tail(nc_en_fr)

    # 3-way held-out paragraphs: join the ar-en and ar-fr tails on the Arabic text
    ae_tail = ae_tail.assign(key=ae_tail["ar"].map(norm_text))
    af_tail = af_tail.assign(key=af_tail["ar"].map(norm_text))
    tri = ae_tail.merge(af_tail[["key", "fr"]], on="key").drop_duplicates("key")
    # length sanity only (no model-based filter, so the test is not biased toward the base model)
    tri = tri[tri.apply(lambda r: 25 <= wc(r.en) <= 160
                        and 1.0 <= wc(r.ar) / wc(r.en) <= 1.8
                        and 0.9 <= wc(r.fr) / wc(r.en) <= 1.7, axis=1)]
    tri = tri.sample(frac=1.0, random_state=SEED)
    print(f"3-way held-out news paragraphs available: {len(tri)}")
    dev = tri.iloc[:N_DEV][["ar", "en", "fr"]].to_dict("records")
    test = tri.iloc[N_DEV:N_DEV + N_TEST][["ar", "en", "fr"]].to_dict("records")

    # pivot English for ar-fr paragraphs (for the teacher)
    ar2en = dict(zip(nc_ar_en["ar"].map(norm_text), nc_ar_en["en"]))

    rows = [pair("nc_ar_en", "ar", r.ar, "en", r.en, r.en, r.en)
            for r in ae_train.itertuples() if ok_pair(r.ar, r.en)]
    pairs += sample(rows, TARGETS["nc_ar_en"])
    rows = []
    for r in af_train.itertuples():
        if ok_pair(r.ar, r.fr):
            en = ar2en.get(norm_text(r.ar))
            rows.append(pair("nc_ar_fr", "ar", r.ar, "fr", r.fr, en, en))
    pairs += sample(rows, TARGETS["nc_ar_fr"])
    rows = [pair("nc_en_fr", "en", e, "fr", f, e, e) for e, f in group_consecutive(ef_train, "en", "fr", 5)
            if ok_pair(e, f)]
    pairs += sample(rows, TARGETS["nc_en_fr"])

    # ---- global voices ----
    for cfg, lang in (("en-ar", "ar"), ("en-fr", "fr")):
        df = load_st_parallel("parallel-sentences-global-voices", cfg)
        df = df.iloc[: int(len(df) * 0.95)]
        rows = [pair(f"gv_en_{lang}", "en", e, lang, x, e, e)
                for e, x in group_consecutive(df, "english", "non_english", 4) if ok_pair(e, x)]
        pairs += sample(rows, TARGETS[f"gv_en_{lang}"])

    # ---- TED talks (single sentences) ----
    for cfg, lang in (("en-ar", "ar"), ("en-fr", "fr")):
        df = load_st_parallel("parallel-sentences-talks", cfg)
        rows = [pair(f"talks_en_{lang}", "en", e, lang, x, e, e)
                for e, x in zip(df["english"], df["non_english"]) if ok_pair(e, x, min_words=5)]
        pairs += sample(rows, TARGETS[f"talks_en_{lang}"])

    # ---- UN parallel corpus (first shard of each pair) ----
    un_shards = {"ar-en": "train-00000-of-00017.parquet", "ar-fr": "train-00000-of-00018.parquet",
                 "en-fr": "train-00000-of-00020.parquet"}
    for cfg, fname in un_shards.items():
        l1, l2 = cfg.split("-")
        df = load_opus("Helsinki-NLP/un_pc", cfg, fname)
        df = df.sample(n=min(len(df), 200_000), random_state=SEED)
        rows = []
        for a, b in zip(df[l1], df[l2]):
            if ok_pair(a, b, min_words=6, max_words=120, max_ratio=2.5):
                en = a if l1 == "en" else (b if l2 == "en" else None)
                rows.append(pair(f"un_{l1}_{l2}", l1, a, l2, b, en, en))
        pairs += sample(rows, TARGETS[f"un_{l1}_{l2}"])

    # ---- Egyptian Arabic ----
    eg_train = read_jsonl(Path(hf_hub_download("Mo-Abdalkader/Egyptian-Arabic-English-Parallel-Corpus",
                                               "SFT/Train/merged/train.jsonl", repo_type="dataset")))
    rows = [pair("egyptian", "ar", r["input"], "en", r["output"], r["output"], r["output"])
            for r in eg_train if ok_pair(r["input"], r["output"], min_words=5)]
    pairs += sample(rows, TARGETS["egyptian"])
    eg_test = read_jsonl(Path(hf_hub_download("Mo-Abdalkader/Egyptian-Arabic-English-Parallel-Corpus",
                                              "SFT/Test/merged/test.jsonl", repo_type="dataset")))
    eg_test = [{"arz": r["input"], "en": r["output"]} for r in eg_test if ok_pair(r["input"], r["output"], min_words=5)]
    eg_test = sample(eg_test, 2_000)

    # ---- mMARCO ----
    pairs += mmarco_pairs(TARGETS["mmarco"])

    df = pd.DataFrame(pairs)

    # ---- de-duplicate and remove anything that overlaps the held-out sets ----
    held = {norm_text(r[l]) for r in dev + test for l in ("ar", "en", "fr")}
    held |= {norm_text(r[l]) for r in eg_test for l in ("arz", "en")}
    before = len(df)
    df["ka"], df["kp"] = df["anchor"].map(norm_text), df["positive"].map(norm_text)
    df = df[~df["ka"].isin(held) & ~df["kp"].isin(held)]
    removed_overlap = before - len(df)
    df = df.drop_duplicates(["ka", "kp"]).drop(columns=["ka", "kp"]).reset_index(drop=True)

    stats["collected_per_source"] = df["source"].value_counts().to_dict()
    stats["removed_overlap_with_test"] = int(removed_overlap)
    stats["n_dev"], stats["n_test"], stats["n_test_egyptian"] = len(dev), len(test), len(eg_test)
    (DATA_DIR / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps(stats, indent=2))
    return df, dev, test, eg_test


def download_ntrex() -> None:
    out = EVAL_DATA / "ntrex"
    out.mkdir(parents=True, exist_ok=True)
    files = {"en": "eng_Latn/newstest2019-ref.eng.txt", "ar": "arb_Arab/newstest2019-ref.arb.txt",
             "fr": "fra_Latn/newstest2019-ref.fra.txt"}
    for lang, f in files.items():
        p = hf_hub_download("davidstap/NTREX", f"data/{f}", repo_type="dataset")
        (out / f"{lang}.txt").write_text(Path(p).read_text(encoding="utf-8"), encoding="utf-8")
    print(f"NTREX-128 saved to {out}")


def main() -> None:
    ensure_dirs()
    raw = DATA_DIR / "raw_pairs.parquet"
    if raw.exists() and (DATA_DIR / "test_news.jsonl").exists():
        print(f"{raw} already exists; delete it to rebuild")
    else:
        df, dev, test, eg_test = collect()
        df.to_parquet(raw)
        write_jsonl(DATA_DIR / "dev_news.jsonl", dev)
        write_jsonl(DATA_DIR / "test_news.jsonl", test)
        write_jsonl(DATA_DIR / "test_egyptian.jsonl", eg_test)
    download_ntrex()


if __name__ == "__main__":
    main()
