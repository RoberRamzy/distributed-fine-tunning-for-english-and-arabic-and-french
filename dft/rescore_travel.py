"""[master] Re-score travel English -> English retrieval with a country-name ground truth.

Port of fine tune/rescore_travel_country.py. Instead of re-encoding (no GPU on the master) it reads
the per-query top-10 rankings that dft.evaluate saved in results/<tag>/retrieval_travel_per_query.csv.

The automatic travel labels (TF-IDF of the answer against templated country pages) point to the wrong
country ~18% of the time. For English questions that name exactly one country, that country's page is
an unambiguous ground truth. Scored three ways:
  A. original labels, all en->en questions
  B. original labels, only the questions that name one country
  C. corrected labels (named country), same questions as B
Output: results/travel_en_en_rescored.csv + travel_en_en_label_noise.txt (read by dft.report)
"""

from __future__ import annotations

import argparse
import re

import pandas as pd
from scipy.stats import binomtest

from .paths import EVAL_DATA, RESULTS

STOP = {"republic", "of", "the", "kingdom", "state", "states", "democratic", "federal", "federative", "islamic",
        "united", "union", "people", "peoples", "socialist", "plurinational", "bolivarian", "commonwealth",
        "principality", "grand", "duchy", "special", "administrative", "region", "and", "china", "s", "arab",
        "independent", "co", "oriental", "sultanate", "federation", "eastern", "central", "south", "north", "new",
        "saint", "st", "great", "britain", "northern", "ireland", "emirates", "islands", "lao"}


def score(truths, rankings) -> pd.DataFrame:
    rows = []
    for t, ids in zip(truths, rankings):
        rk = ids.index(t) + 1 if t in ids else None
        rows.append({"h1": int(rk == 1), "h5": int(rk is not None and rk <= 5),
                     "h10": int(rk is not None), "mrr": 1 / rk if rk else 0.0})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["base", "old_lora", "new"])
    args = ap.parse_args()
    corpus = pd.read_parquet(EVAL_DATA / "corpora" / "travel_corpus.parquet")
    corpus["doc_id"] = corpus["doc_id"].astype(str)
    keys = {r.doc_id: {w for w in re.findall(r"[a-z]+", r.country.lower()) if w not in STOP and len(w) > 3}
            for r in corpus[corpus["language"] == "english"].itertuples()}

    per = {}
    for tag in args.tags:
        f = RESULTS / tag / "retrieval_travel_per_query.csv"
        if not f.exists():
            raise SystemExit(f"{f} missing: run dft.evaluate for '{tag}' first")
        d = pd.read_csv(f, dtype={"expected_doc_id": str, "top10": str})
        d = d[(d["query_lang"] == "en") & (d["doc_lang"] == "en")].reset_index(drop=True)
        d["ranked"] = d["top10"].fillna("").map(lambda s: s.split("|") if s else [])
        per[tag] = d

    allq = per[args.tags[0]]
    named = allq["question"].map(lambda t: [d for d, k in keys.items() if k and k & set(re.findall(r"[a-z]+", t.lower()))])
    sel = named.map(len) == 1
    truth = named[sel].str[0]
    wrong_pct = (allq.loc[sel, "expected_doc_id"] != truth).mean() * 100

    S = {}
    for tag, d in per.items():
        S[(tag, "A")] = score(d["expected_doc_id"], d["ranked"])
        S[(tag, "B")] = score(d.loc[sel, "expected_doc_id"], d.loc[sel, "ranked"])
        S[(tag, "C")] = score(truth, d.loc[sel, "ranked"])

    n_sel = int(sel.sum())
    names = {"A": f"A. Original labels, all {len(allq)} queries",
             "B": f"B. Original labels, the {n_sel} country-naming queries",
             "C": f"C. Corrected labels (named country), same {n_sel} queries"}
    out = []
    for s in "ABC":
        for met, lbl in [("h1", "Hit@1"), ("h5", "Hit@5"), ("h10", "Hit@10"), ("mrr", "MRR@10")]:
            r = {"labels": names[s], "metric": lbl}
            for t in args.tags:
                r[t] = round(S[(t, s)][met].mean() * 100, 1)
            if "base" in per and "new" in per:
                r["Δ new vs base"] = round(r["new"] - r["base"], 1)
                if "old_lora" in per:
                    r["Δ old vs base"] = round(r["old_lora"] - r["base"], 1)
                if met != "mrr":
                    b, n = S[("base", s)][met], S[("new", s)][met]
                    g, l = int(((n == 1) & (b == 0)).sum()), int(((n == 0) & (b == 1)).sum())
                    r["new: gained/lost"] = f"{g}/{l}"
                    r["p (new vs base)"] = round(binomtest(g, g + l).pvalue, 4) if g + l else 1.0
            out.append(r)
    df = pd.DataFrame(out)
    df.to_csv(RESULTS / "travel_en_en_rescored.csv", index=False)
    (RESULTS / "travel_en_en_label_noise.txt").write_text(f"{wrong_pct:.1f}\n{n_sel}\n")
    print(df.to_string(index=False))
    print(f"\nlabel disagrees with the named country: {wrong_pct:.1f}% of {n_sel} queries")


if __name__ == "__main__":
    main()
