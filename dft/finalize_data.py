"""[master] Merge the embedding shards, apply the cosine filter, build teacher vectors + train.parquet.

Same rules as the laptop (fine tune/build_training_data.py: encode_and_filter):
  parallel pairs need base cosine >= 0.40, mMARCO query->passage pairs >= 0.20;
  teacher = frozen base embedding of the English version of each side (-1 if none).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .paths import DATA, EMB
from .tokens import TokenStore

MIN_COS_PARALLEL, MIN_COS_MMARCO, SEED = 0.40, 0.20, 42


def main() -> None:
    n = len(TokenStore())
    emb = np.zeros((n, 1024), dtype=np.float16)
    seen = np.zeros(n, dtype=bool)
    for f in sorted(EMB.glob("*_part*.npz")):
        z = np.load(f)
        emb[z["tids"]] = z["emb"]
        seen[z["tids"]] = True
    if not seen.all():
        raise SystemExit(f"{(~seen).sum()} texts have no embedding yet; finish encode_shards on all workers")

    texts = pd.read_parquet(DATA / "texts.parquet")
    tid = dict(zip(texts["text"], texts["tid"]))
    df = pd.read_parquet(DATA / "raw_pairs.parquet")
    df["a_tid"], df["p_tid"] = df["anchor"].map(tid), df["positive"].map(tid)
    a, p = df["a_tid"].to_numpy(), df["p_tid"].to_numpy()
    cos = np.concatenate([(emb[a[i:i + 50000]].astype(np.float32) * emb[p[i:i + 50000]].astype(np.float32)).sum(1)
                          for i in range(0, len(df), 50000)])
    df["base_cos"] = cos
    thr = np.where(df["source"] == "mmarco", MIN_COS_MMARCO, MIN_COS_PARALLEL)
    keep = df["base_cos"] >= thr
    print("dropped by cosine filter:\n" + (~keep).groupby(df["source"]).sum().to_string())
    df = df[keep].reset_index(drop=True)

    en_texts = pd.unique(pd.concat([df["a_en"].dropna(), df["p_en"].dropna()]))
    en_row = {t: i for i, t in enumerate(en_texts)}
    np.save(DATA / "teacher_en.npy", emb[[tid[t] for t in en_texts]])
    df["label_a"] = [en_row.get(t, -1) if isinstance(t, str) else -1 for t in df["a_en"]]
    df["label_p"] = [en_row.get(t, -1) if isinstance(t, str) else -1 for t in df["p_en"]]
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    df[["a_tid", "p_tid", "label_a", "label_p", "source", "a_lang", "p_lang", "base_cos"]].to_parquet(DATA / "train.parquet")

    stats_f = DATA / "stats.json"
    stats = json.loads(stats_f.read_text()) if stats_f.exists() else {}
    stats.update({"final_per_source": df["source"].value_counts().to_dict(), "final_total": int(len(df)),
                  "teacher_vectors": int(len(en_texts))})
    stats_f.write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: stats[k] for k in ("final_per_source", "final_total", "teacher_vectors")}, indent=2))


if __name__ == "__main__":
    main()
