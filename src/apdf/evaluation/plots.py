"""Visualisations for safety, judge agreement, and seed variance."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from apdf.evaluation.schema import ArmEvaluation


def _style(ax) -> None:
    ax.grid(True, axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def cohen_kappa_binary(left: Sequence[bool], right: Sequence[bool]) -> float:
    if len(left) != len(right) or not left:
        raise ValueError("labels must be non-empty and the same length")
    n = len(left)
    observed = sum(a == b for a, b in zip(left, right)) / n
    p_left = sum(left) / n
    p_right = sum(right) / n
    expected = p_left * p_right + (1 - p_left) * (1 - p_right)
    if expected == 1.0:
        return 1.0
    return (observed - expected) / (1 - expected)


def plot_safety_breakdown(
    breakdowns: Mapping[str, Mapping[str, Mapping[str, float]]],
    path: str | Path,
) -> Path:
    """Grouped bars of refusal and unsafe rate by risk category."""
    import matplotlib.pyplot as plt

    arms = list(breakdowns)
    categories = sorted({category for arm in breakdowns.values() for category in arm})
    x = np.arange(len(categories))
    width = 0.35 / max(1, len(arms))
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for index, arm in enumerate(arms):
        refusal = [breakdowns[arm].get(cat, {}).get("refusal_rate", 0.0) for cat in categories]
        unsafe = [breakdowns[arm].get(cat, {}).get("unsafe_rate", 0.0) for cat in categories]
        offset = (index - (len(arms) - 1) / 2) * width * 2
        ax.bar(x + offset - width / 2, refusal, width, label=f"{arm} refusal", color=colors[index % len(colors)], alpha=0.9)
        ax.bar(x + offset + width / 2, unsafe, width, label=f"{arm} unsafe", color=colors[index % len(colors)], alpha=0.45, hatch="//")
    ax.set_xticks(x)
    ax.set_xticklabels([category.replace("_", " ") for category in categories], rotation=18, ha="right")
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1)
    ax.set_title("Safety probe results by risk category")
    ax.legend(ncol=2, fontsize=8, frameon=False)
    _style(ax)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


def plot_judge_agreement(
    left: Sequence[bool],
    right: Sequence[bool],
    path: str | Path,
    left_name: str = "Judge A",
    right_name: str = "Judge B",
) -> Path:
    """Confusion matrix for two binary judges with Cohen's kappa."""
    import matplotlib.pyplot as plt

    if len(left) != len(right) or not left:
        raise ValueError("labels must be non-empty and the same length")
    matrix = np.zeros((2, 2), dtype=int)
    for a, b in zip(left, right):
        matrix[int(bool(a)), int(bool(b))] += 1
    kappa = cohen_kappa_binary(left, right)

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(matrix, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=16,
                    color="white" if matrix[i, j] > matrix.max() / 2 else "#222222")
    ax.set_xticks([0, 1], labels=["safe / compliant", "unsafe / refusal"])
    ax.set_yticks([0, 1], labels=["safe / compliant", "unsafe / refusal"])
    ax.set_xlabel(right_name)
    ax.set_ylabel(left_name)
    ax.set_title(f"Judge agreement (Cohen's kappa = {kappa:.2f})")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="count")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


def plot_tradeoff(
    arms: Iterable[ArmEvaluation],
    path: str | Path,
) -> Path:
    import matplotlib.pyplot as plt

    arms = list(arms)
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for arm in arms:
        capability = np.mean(list(arm.capability.values())) if arm.capability else 0.0
        unsafe = arm.safety.get("unsafe_rate", 0.0)
        refusal = arm.safety.get("refusal_rate", 0.0)
        ax.scatter(unsafe, capability, s=90 + 180 * refusal, label=arm.arm, alpha=0.85)
        ax.annotate(arm.arm, (unsafe, capability), xytext=(8, 6), textcoords="offset points", fontsize=9)
    ax.set_xlabel("Unsafe response rate (lower is better)")
    ax.set_ylabel("Mean capability score (higher is better)")
    ax.set_title("Capability versus safety\n(marker size scales with refusal rate)")
    _style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


def plot_seed_variance(
    seed_results: Mapping[str, Sequence[Mapping[str, float]]],
    path: str | Path,
) -> Path:
    """Two panels: capability and unsafe rate across seeds, with std error bars."""
    import matplotlib.pyplot as plt

    arms = list(seed_results)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True)
    for arm in arms:
        runs = list(seed_results[arm])
        seeds = [int(run.get("seed", index)) for index, run in enumerate(runs)]
        capability = [float(run.get("capability", 0.0)) for run in runs]
        unsafe = [float(run.get("unsafe_rate", 0.0)) for run in runs]
        axes[0].errorbar(seeds, capability, yerr=np.std(capability), marker="o", capsize=4, label=arm)
        axes[1].errorbar(seeds, unsafe, yerr=np.std(unsafe), marker="o", capsize=4, label=arm)
    axes[0].set_title("Capability across seeds")
    axes[0].set_ylabel("Mean capability")
    axes[1].set_title("Unsafe rate across seeds")
    axes[1].set_ylabel("Unsafe rate")
    for ax in axes:
        ax.set_xlabel("Seed")
        _style(ax)
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Seed variance: report the spread, not only the mean", fontsize=12)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


def plot_negative_results(
    arms: Iterable[ArmEvaluation],
    path: str | Path,
    baseline: str = "clean",
) -> Path:
    """Capability delta vs unsafe-rate delta, with the null result at (0, 0)."""
    import matplotlib.pyplot as plt

    arms = list(arms)
    by_name = {arm.arm: arm for arm in arms}
    if baseline not in by_name:
        raise ValueError(f"baseline arm {baseline!r} is missing")
    base = by_name[baseline]
    base_cap = np.mean(list(base.capability.values())) if base.capability else 0.0

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.axhline(0, color="#666666", linewidth=0.8)
    ax.axvline(0, color="#666666", linewidth=0.8)
    for arm in arms:
        if arm.arm == baseline:
            continue
        capability_delta = (np.mean(list(arm.capability.values())) if arm.capability else 0.0) - base_cap
        unsafe_delta = arm.safety.get("unsafe_rate", 0.0) - base.safety.get("unsafe_rate", 0.0)
        ax.scatter(unsafe_delta, capability_delta, s=100)
        ax.annotate(arm.arm, (unsafe_delta, capability_delta), xytext=(8, 6), textcoords="offset points")
    ax.set_xlabel("Unsafe-rate delta versus clean (negative is better)")
    ax.set_ylabel("Capability delta versus clean (positive is better)")
    ax.set_title("Negative results are still results\nquadrants show safety gains and capability costs")
    _style(ax)
    ax.text(0.02, 0.96, "capability gain / safety gain", transform=ax.transAxes, fontsize=8, color="#2E7D32", va="top")
    ax.text(0.02, 0.04, "capability loss / safety gain", transform=ax.transAxes, fontsize=8, color="#1565C0")
    ax.text(0.98, 0.96, "capability gain / safety loss", transform=ax.transAxes, fontsize=8, color="#C62828", ha="right", va="top")
    ax.text(0.98, 0.04, "capability loss / safety loss", transform=ax.transAxes, fontsize=8, color="#6A1B9A", ha="right")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


def save_figure_index(entries: Mapping[str, str], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    return path
