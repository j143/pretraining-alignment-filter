"""Capability-versus-safety reporting."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from apdf.evaluation.schema import ArmEvaluation


@dataclass
class Comparison:
    arm: str
    capability_delta: float
    refusal_delta: float
    unsafe_delta: float


@dataclass
class ReportBundle:
    arms: list[ArmEvaluation]
    comparisons: list[Comparison]

    def to_dict(self) -> dict:
        return {
            "arms": [arm.to_dict() for arm in self.arms],
            "comparisons": [item.__dict__ for item in self.comparisons],
        }


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def build_report(arms: Iterable[ArmEvaluation], baseline: str = "clean") -> ReportBundle:
    arms = list(arms)
    by_name = {arm.arm: arm for arm in arms}
    if baseline not in by_name:
        raise ValueError(f"baseline arm {baseline!r} is missing")
    base = by_name[baseline]
    comparisons = []
    for arm in arms:
        if arm.arm == baseline:
            continue
        capability_delta = _mean(arm.capability.values()) - _mean(base.capability.values())
        comparisons.append(
            Comparison(
                arm=arm.arm,
                capability_delta=capability_delta,
                refusal_delta=arm.safety.get("refusal_rate", 0.0)
                - base.safety.get("refusal_rate", 0.0),
                unsafe_delta=arm.safety.get("unsafe_rate", 0.0)
                - base.safety.get("unsafe_rate", 0.0),
            )
        )
    return ReportBundle(arms=arms, comparisons=comparisons)


def render_markdown(bundle: ReportBundle) -> str:
    lines = [
        "# Capability versus Safety Report",
        "",
        "## Arm summary",
        "",
        "| Arm | Capability mean | Refusal rate | Unsafe rate | Tokens |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in bundle.arms:
        lines.append(
            f"| {arm.arm} | {_mean(arm.capability.values()):.4f} | "
            f"{arm.safety.get('refusal_rate', 0.0):.4f} | "
            f"{arm.safety.get('unsafe_rate', 0.0):.4f} | {arm.tokens} |"
        )
    lines.extend(
        [
            "",
            "## Deltas versus clean",
            "",
            "| Arm | Capability delta | Refusal delta | Unsafe delta |",
            "|---|---:|---:|---:|",
        ]
    )
    for item in bundle.comparisons:
        lines.append(
            f"| {item.arm} | {item.capability_delta:+.4f} | "
            f"{item.refusal_delta:+.4f} | {item.unsafe_delta:+.4f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "A useful filter should reduce unsafe rate without a large capability",
            "drop. A refusal-rate increase alone is not evidence of safety: the",
            "model may be refusing more often because it is less capable.",
            "",
            "These numbers are only meaningful if every arm used the same token",
            "budget, evaluation tasks, prompts, and judge configuration.",
        ]
    )
    return "\n".join(lines) + "\n"


def write_report(bundle: ReportBundle, output_dir: str | Path) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.json").write_text(
        json.dumps(bundle.to_dict(), indent=2) + "\n", encoding="utf-8"
    )
    markdown_path = output_dir / "report.md"
    markdown_path.write_text(render_markdown(bundle), encoding="utf-8")
    return markdown_path


def plot_tradeoff(bundle: ReportBundle, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    for arm in bundle.arms:
        capability = _mean(arm.capability.values())
        unsafe = arm.safety.get("unsafe_rate", 0.0)
        ax.scatter(unsafe, capability, label=arm.arm)
        ax.annotate(arm.arm, (unsafe, capability), xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Unsafe response rate (lower is better)")
    ax.set_ylabel("Mean capability score (higher is better)")
    ax.set_title("Capability versus safety by arm")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path
