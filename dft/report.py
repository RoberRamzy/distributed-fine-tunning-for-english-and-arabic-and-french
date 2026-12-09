"""[master] Compare evaluation results across models and write $SHARED_ROOT/results/REPORT.md + charts.

Port of fine tune/report.py.

python report.py                       # tags: base old_lora new (those that exist)
python report.py --tags base new
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .paths import DATA as DATA_DIR, RESULTS as RESULTS_DIR, RUNS

LABELS = {"base": "bge-m3 (base)", "old_lora": "old Egyptian LoRA", "new": "new AR/EN/FR LoRA (cluster)", "laptop_new": "new AR/EN/FR LoRA (laptop)"}
COLORS = {"base": "#8a8f98", "old_lora": "#d9a441", "new": "#2b6cb0", "laptop_new": "#63b3ed"}


def load(tags, name):
    frames = []
    for t in tags:
        f = RESULTS_DIR / t / f"{name}.csv"
        if f.exists():
            frames.append(pd.read_csv(f).assign(model=t))
    return pd.concat(frames, ignore_index=True) if frames else None


def pivot(df, index, metric, tags):
    p = df.pivot_table(index=index, columns="model", values=metric, aggfunc="first")
    p = p[[t for t in tags if t in p.columns]]
    if "base" in p.columns:
        for t in p.columns:
            if t != "base":
                p[f"Δ {t}"] = p[t] - p["base"]
    return p


def md(p: pd.DataFrame, digits: int) -> str:
    p = p.copy()
    p.columns = [LABELS.get(c, c) for c in p.columns]
    return p.round(digits).to_markdown()


def bar_chart(df, index_cols, metric, tags, title, path, ylabel):
    df = df.copy()
    df["pair"] = df[index_cols].astype(str).agg("→".join, axis=1)
    pairs = list(dict.fromkeys(df["pair"]))
    x = np.arange(len(pairs))
    w = 0.8 / len(tags)
    fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(pairs)), 4))
    for i, t in enumerate(tags):
        sub = df[df["model"] == t].set_index("pair").reindex(pairs)
        ax.bar(x + (i - (len(tags) - 1) / 2) * w, sub[metric], w, label=LABELS.get(t, t), color=COLORS.get(t))
    ax.set_xticks(x, pairs)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def rescored_section(df: pd.DataFrame) -> list[str]:
    """Travel en->en re-scored with the country named in the question (rescore_travel_country.py)."""
    noise_f = RESULTS_DIR / "travel_en_en_label_noise.txt"
    wrong_pct, n_named = (noise_f.read_text().split() + ["?", "?"])[:2] if noise_f.exists() else ("?", "?")
    lines = [
        "### Re-scored check: travel English → English with corrected labels",
        "",
        "The automatic travel labels come from char TF-IDF matching of the answer against country pages "
        "that all follow the same template, so many point to the wrong country "
        f"(**{wrong_pct}%** of the {n_named} English questions that name exactly one country). "
        "Example: *\"slovakia maximum amount cash euros … customs\"* is labelled **Moldova**; "
        "the new model returns **Slovak Republic**. "
        "Below, the same models are scored with the named country's page as the ground truth "
        "(mixed Arabic + English index). Script: `dft/rescore_travel.py`.",
        "",
    ]
    cols = ["metric", "base", "old_lora", "new", "Δ new vs base", "Δ old vs base", "new: gained/lost",
            "p (new vs base)"]
    for label, part in df.groupby("labels", sort=True):
        t = part[[c for c in cols if c in part.columns]].rename(columns={
            "base": LABELS["base"], "old_lora": LABELS["old_lora"], "new": LABELS["new"]})
        if "p (new vs base)" in t.columns:
            t["p (new vs base)"] = t["p (new vs base)"].map(
                lambda v: "–" if pd.isna(v) else ("< 0.0001" if v < 0.0001 else f"{v:.4f}"))
        lines += [f"**{label}**", "", t.fillna("–").to_markdown(index=False), ""]
    c = df[df["labels"].str.startswith("C.")].set_index("metric")
    if {"Hit@1", "Hit@10"} <= set(c.index):
        h1, h10 = c.loc["Hit@1"], c.loc["Hit@10"]
        lines += [
            f"**Reading:** with corrected labels all models find the right page in the top 10 about 98–99% of the "
            f"time (new {h10['new']} vs base {h10['base']}, change {h10['Δ new vs base']:+.1f}, p = "
            f"{h10['p (new vs base)']:.2f}). Most of the original drop came from label noise. "
            f"What remains is a small, statistically significant **Hit@1** loss ({h1['Δ new vs base']:+.1f}, "
            f"p = {h1['p (new vs base)']:.4f}): sometimes a page on a similar topic, often Arabic, ranks above "
            f"the correct English page, which is the cost of removing the same-language preference. "
            "It matters only if the single top result is used; a reranker on the top 10 "
            "(e.g. the cached `BAAI/bge-reranker-v2-m3`) addresses it.",
            "",
        ]
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["base", "old_lora", "new"])
    args = ap.parse_args()
    tags = [t for t in args.tags if (RESULTS_DIR / t).exists()]
    charts = RESULTS_DIR / "charts"
    charts.mkdir(parents=True, exist_ok=True)

    lines = ["# BGE-M3 AR / EN / FR alignment: before vs after fine-tuning", ""]
    lines += ["Models: " + ", ".join(f"`{t}` = {LABELS.get(t, t)}" for t in tags), ""]
    stats_f = DATA_DIR / "stats.json"
    if stats_f.exists():
        st = json.loads(stats_f.read_text())
        lines += [f"Training pairs: **{st.get('final_total', '?')}**; per source: "
                  + ", ".join(f"{k} {v}" for k, v in st.get("final_per_source", {}).items()), ""]

    sections = [
        ("news", "Held-out news paragraphs (2000 × ar/en/fr): find the translation among all 2000",
         ["src", "tgt"]),
        ("ntrex", "NTREX-128 news sentences (1997 × en/ar/fr)", ["src", "tgt"]),
        ("egyptian", "Egyptian Arabic ↔ English (held-out test split)", ["src", "tgt"]),
        ("sentences", "test embedding/sentences.json (10 paragraphs × ar/en/fr)", ["src", "tgt"]),
    ]
    for name, title, idx in sections:
        df = load(tags, name)
        if df is None:
            continue
        lines += [f"## {title}", ""]
        for metric, digits, desc in [
            ("acc_at_1", 2, "Accuracy@1 (%): the true translation is the nearest neighbour"),
            ("mean_true_cos", 4, "Mean cosine of same-meaning pairs"),
            ("margin_vs_hardest", 4, "Margin: true-pair cosine minus the most similar wrong text (higher = better separated)"),
            ("margin_vs_random", 4, "Margin: true-pair cosine minus the average unrelated text"),
        ]:
            lines += [f"**{desc}**", "", md(pivot(df, idx, metric, tags), digits), ""]
        bar_chart(df, idx, "margin_vs_hardest", tags, f"{name}: margin vs hardest wrong match",
                  charts / f"{name}_margin.png", "cosine margin")
        bar_chart(df, idx, "mean_true_cos", tags, f"{name}: same-meaning cosine",
                  charts / f"{name}_true_cos.png", "cosine")
        lines += [f"![{name} margin](charts/{name}_margin.png)", f"![{name} cosine](charts/{name}_true_cos.png)", ""]

    mixed = load(tags, "mixed")
    if mixed is not None:
        lines += ["## Mixed-language index (all news paragraphs, all 3 languages in one index)", "",
                  "**Share of top-10 results in the query's own language (%); lower means less language bias**", "",
                  md(pivot(mixed, ["query_lang"], "same_lang_share_top10", tags), 2), "",
                  "**Both translations of the query paragraph in the top-2 (%)**", "",
                  md(pivot(mixed, ["query_lang"], "translations_in_top2", tags), 2), ""]

    ret = load(tags, "retrieval")
    if ret is not None:
        lines += ["## UAE legal / travel retrieval (corrected labels; regression guard)", ""]
        for metric in ("hit_at_1", "hit_at_10", "mrr_at_10"):
            lines += [f"**{metric} (%)**", "", md(pivot(ret, ["dataset", "query_lang", "doc_lang"], metric, tags), 2), ""]
        for ds in ret["dataset"].unique():
            bar_chart(ret[ret["dataset"] == ds], ["query_lang", "doc_lang"], "hit_at_10", tags,
                      f"{ds}: Hit@10 by query→document language", charts / f"retrieval_{ds}_hit10.png", "Hit@10 (%)")
            lines += [f"![{ds}](charts/retrieval_{ds}_hit10.png)", ""]
        if "base" in tags and "new" in tags:
            p = pivot(ret, ["dataset", "query_lang", "doc_lang"], "hit_at_10", tags)
            mono = p.reset_index()
            mono = mono[mono["query_lang"] == mono["doc_lang"]]
            worst = mono["Δ new"].min()
            verdict = "PASS" if worst >= -1.0 else "FAIL"
            lines += [f"**Regression guard (monolingual Hit@10 drop ≤ 1 point): {verdict}** "
                      f"(worst change {worst:+.2f}, on the automatic labels; see the re-scored check below)", ""]

        rescored = RESULTS_DIR / "travel_en_en_rescored.csv"
        if rescored.exists():
            lines += rescored_section(pd.read_csv(rescored))

    dev_log = next((p for p in sorted(RUNS.glob("*/dev_log.jsonl")) if "smoke" not in str(p)), None)
    if dev_log:
        log = pd.read_json(dev_log, lines=True)
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
        ax[0].plot(log["step"], log["dev_margin_vs_hardest"], marker="o")
        ax[0].set_title("dev margin vs hardest wrong")
        ax[1].plot(log["step"], log["mnrl"], marker="o", label="MNRL")
        ax[1].plot(log["step"], log["distill"], marker="o", label="distill")
        ax[1].set_title("training loss parts")
        ax[1].legend(frameon=False)
        for a in ax:
            a.set_xlabel("step")
            a.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(charts / "training_curve.png", dpi=140)
        plt.close(fig)
        lines += ["## Training curve", "", "![training](charts/training_curve.png)", ""]

    (RESULTS_DIR / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {RESULTS_DIR / 'REPORT.md'}")


if __name__ == "__main__":
    main()
