"""Generate the full figure set for the evaluation report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from apdf.evaluation.plots import (
    plot_judge_agreement,
    plot_negative_results,
    plot_safety_breakdown,
    plot_seed_variance,
    plot_tradeoff,
)
from apdf.evaluation.schema import ArmEvaluation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True, help="JSON with arms, safety_breakdown, judge labels, seed results")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    payload = json.loads(Path(args.results).read_text(encoding="utf-8"))
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    arms = [ArmEvaluation.from_dict(item) for item in payload["arms"]]

    plot_tradeoff(arms, out / "tradeoff.png")
    plot_negative_results(arms, out / "negative_results.png")
    if "safety_breakdown" in payload:
        plot_safety_breakdown(payload["safety_breakdown"], out / "safety_breakdown.png")
    if "judge_agreement" in payload:
        plot_judge_agreement(
            payload["judge_agreement"]["left"],
            payload["judge_agreement"]["right"],
            out / "judge_agreement.png",
        )
    if "seed_results" in payload:
        plot_seed_variance(payload["seed_results"], out / "seed_variance.png")
    print(f"wrote figures to {out}")


if __name__ == "__main__":
    main()
