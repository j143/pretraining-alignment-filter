"""Plot perplexity-gap deltas with bootstrap intervals."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence


def plot_perplexity_deltas(rows: Sequence[dict], path: str | Path) -> Path:
    """rows: dicts with arm, gap_delta{mean,lo,hi}, neutral_delta{mean,lo,hi}."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    titles = [
        ("gap_delta", "Risk-text gap vs clean\n(positive = risky text modelled worse)"),
        ("neutral_delta", "Neutral-text change vs clean\n(near 0 = capability intact)"),
    ]
    arms = [row["arm"] for row in rows]
    for ax, (key, title) in zip(axes, titles):
        means = [row[key]["mean"] for row in rows]
        err = [
            [row[key]["mean"] - row[key]["lo"] for row in rows],
            [row[key]["hi"] - row[key]["mean"] for row in rows],
        ]
        ax.barh(arms, means, xerr=err, color="#4C72B0", alpha=0.85, capsize=4)
        ax.axvline(0, color="#666666", linewidth=0.8)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Change in log-perplexity (95% bootstrap interval)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path
