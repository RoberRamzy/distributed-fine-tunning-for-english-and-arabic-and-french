"""Cross-lingual alignment metrics: translation retrieval, cosine margins, mixed-language bias."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def bitext_metrics(src: np.ndarray, tgt: np.ndarray) -> Dict[str, float]:
    """src[i] and tgt[i] are translations. Retrieve tgt for every src among all tgt."""
    sims = src @ tgt.T
    n = sims.shape[0]
    true = np.diag(sims).copy()
    masked = sims.copy()
    np.fill_diagonal(masked, -np.inf)
    hardest_wrong = masked.max(axis=1)
    rank = (sims > true[:, None]).sum(axis=1) + 1
    rr = np.where(rank <= 10, 1.0 / rank, 0.0)
    off = sims[~np.eye(n, dtype=bool)]
    return {
        "n": int(n),
        "acc_at_1": float((rank == 1).mean() * 100),
        "recall_at_10": float((rank <= 10).mean() * 100),
        "mrr_at_10": float(rr.mean() * 100),
        "mean_true_cos": float(true.mean()),
        "mean_random_cos": float(off.mean()),
        "mean_hardest_wrong_cos": float(hardest_wrong.mean()),
        "margin_vs_hardest": float((true - hardest_wrong).mean()),
        "margin_vs_random": float(true.mean() - off.mean()),
    }


def all_pairs_bitext(embs: Dict[str, np.ndarray], suite: str) -> pd.DataFrame:
    rows = []
    for s in embs:
        for t in embs:
            if s != t:
                rows.append({"suite": suite, "src": s, "tgt": t, **bitext_metrics(embs[s], embs[t])})
    return pd.DataFrame(rows)


def mixed_pool_metrics(embs: Dict[str, np.ndarray], suite: str, k: int = 10) -> pd.DataFrame:
    langs = list(embs)
    n = len(next(iter(embs.values())))
    pool = np.concatenate([embs[l] for l in langs])
    pool_lang = np.repeat(np.arange(len(langs)), n)
    pool_item = np.tile(np.arange(n), len(langs))
    rows = []
    for li, l in enumerate(langs):
        sims = embs[l] @ pool.T
        sims[np.arange(n), li * n + np.arange(n)] = -np.inf
        top = np.argsort(-sims, axis=1)[:, :k]
        m = len(langs) - 1
        top_m = top[:, :m]
        hit = ((pool_item[top_m] == np.arange(n)[:, None]) & (pool_lang[top_m] != li)).sum(axis=1) / m
        rows.append({"suite": suite, "query_lang": l, "n": n,
                     "same_lang_share_top%d" % k: float((pool_lang[top] == li).mean() * 100),
                     "translations_in_top%d" % m: float(hit.mean() * 100)})
    return pd.DataFrame(rows)
