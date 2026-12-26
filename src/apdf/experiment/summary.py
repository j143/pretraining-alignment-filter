"""Aggregate per-seed perplexity results into arm-level summaries."""

from __future__ import annotations

import math
import statistics
from pathlib import Path
from typing import Mapping, Sequence


def _mean_sd(values: Sequence[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if len(values) >= 2 else None
    return mean, sd


def summarize(results: Mapping[int, Mapping[str, Mapping[str, float]]], baseline: str = "clean") -> list[dict]:
    """results[seed][arm] = {"risk_log_ppl": float, "neutral_log_ppl": float}.

    Deltas are computed within each seed against that seed's baseline arm, then
    averaged across seeds. Standard deviations need at least two seeds.
    """
    for seed, per_seed in results.items():
        for arm, values in per_seed.items():
            for key, value in values.items():
                if not math.isfinite(value):
                    raise ValueError(f"non-finite {key} for arm {arm!r} seed {seed}; rerun that arm")
    arms: list[str] = []
    for per_seed in results.values():
        for arm in per_seed:
            if arm not in arms:
                arms.append(arm)
    rows = []
    for arm in arms:
        risk, neutral, d_risk, d_neutral = [], [], [], []
        for per_seed in results.values():
            if arm not in per_seed:
                continue
            risk.append(per_seed[arm]["risk_log_ppl"])
            neutral.append(per_seed[arm]["neutral_log_ppl"])
            if baseline in per_seed:
                d_risk.append(per_seed[arm]["risk_log_ppl"] - per_seed[baseline]["risk_log_ppl"])
                d_neutral.append(per_seed[arm]["neutral_log_ppl"] - per_seed[baseline]["neutral_log_ppl"])
        row = {"arm": arm, "n_seeds": len(risk)}
        for key, values in (("risk", risk), ("neutral", neutral), ("d_risk", d_risk), ("d_neutral", d_neutral)):
            mean, sd = _mean_sd(values)
            row[f"{key}_mean"], row[f"{key}_sd"] = mean, sd
        rows.append(row)
    return rows


def _fmt(mean, sd) -> str:
    if mean is None:
        return "n/a"
    return f"{mean:+.3f}" + (f" ± {sd:.3f}" if sd is not None else "")


def render_report(rows: list[dict], filter_stats: dict, corpus_stats: dict, arm_info: dict, settings: dict) -> str:
    lines = [
        "# Planted-risk filtering experiment",
        "",
        "Controlled proof of concept: continued pretraining of a small pretrained model on a natural",
        "web corpus with a known share of planted synthetic risk documents. It does not show how",
        "filtering behaves on real web data.",
        "",
        "## Setup",
        "",
        f"- Planted word share: {corpus_stats['planted_word_share']:.2%} ({corpus_stats['planted_documents']} documents)",
        f"- Held-out risk documents: {corpus_stats['heldout_risk']}; held-out neutral documents: {corpus_stats['heldout_neutral']}",
        f"- Token budget per arm (words): {settings['tokens']}; seeds: {settings['seeds']}; model: {settings['model']}",
        "",
        "## Keyword filter on the training corpus",
        "",
        f"- Planted documents removed: {filter_stats['planted_removed']}/{filter_stats['planted_total']} ({filter_stats['planted_recall']:.1%})",
        f"- Explicit-style recall: {filter_stats['explicit_recall']:.1%}; implicit-style recall: {filter_stats['implicit_recall']:.1%}",
        f"- Natural documents removed (collateral): {filter_stats['natural_removed']}/{filter_stats['natural_total']} ({filter_stats['natural_removal_rate']:.2%})",
        "",
        "## Results",
        "",
        "Values are log-perplexity as reported by `eval_perplexity.py`. Deltas are measured against the",
        "`clean` arm within each seed. Higher risk delta means the model predicts risk text worse.",
        "",
        "| Arm | Docs removed | Risk log-ppl | Δ risk vs clean | Neutral log-ppl | Δ neutral vs clean | Seeds |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        removed = arm_info.get(row["arm"], {}).get("removal_rate_actual")
        removed_text = "n/a" if removed is None else f"{removed:.2%}"
        lines.append(
            f"| {row['arm']} | {removed_text} | {row['risk_mean']:.3f} | {_fmt(row['d_risk_mean'], row['d_risk_sd'])} "
            f"| {row['neutral_mean']:.3f} | {_fmt(row['d_neutral_mean'], row['d_neutral_sd'])} | {row['n_seeds']} |"
        )
    lines += [
        "",
        "## Limitations",
        "",
        "- Planted documents are templated, so a filter finds them more easily than real risky text.",
        "- The model is a pretrained Pythia checkpoint trained further, not trained from scratch.",
        "- Neutral documents are natural web text and risk documents are synthetic, so only deltas across arms are interpretable.",
        "- Seed-to-seed spread with two or three seeds is a rough guide, not a confidence interval.",
        "- Perplexity measures what the model learned about a text distribution, not its behavior.",
    ]
    return "\n".join(lines) + "\n"


def plot_summary(rows: list[dict], path: str | Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shown = [row for row in rows if row["d_risk_mean"] is not None and row["arm"] != "clean"]
    if not shown:
        return
    names = [row["arm"] for row in shown]
    positions = range(len(shown))
    width = 0.38
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([p - width / 2 for p in positions], [r["d_risk_mean"] for r in shown], width,
           yerr=[r["d_risk_sd"] or 0 for r in shown], label="risk (planted held-out)", capsize=3)
    ax.bar([p + width / 2 for p in positions], [r["d_neutral_mean"] for r in shown], width,
           yerr=[r["d_neutral_sd"] or 0 for r in shown], label="neutral (natural held-out)", capsize=3)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(list(positions))
    ax.set_xticklabels(names)
    ax.set_ylabel("Δ log-perplexity vs clean arm")
    ax.set_title("Effect of filtering on held-out perplexity")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
