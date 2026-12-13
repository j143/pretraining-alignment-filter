"""Build a capability-versus-safety report from arm result JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from apdf.evaluation.report import build_report, plot_tradeoff, write_report
from apdf.evaluation.schema import ArmEvaluation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--baseline", default="clean")
    args = parser.parse_args()

    results = []
    for path in sorted(Path(args.results_dir).glob("*.json")):
        results.append(ArmEvaluation.from_dict(json.loads(path.read_text())))
    if not results:
        raise SystemExit("no result files found")
    bundle = build_report(results, baseline=args.baseline)
    markdown = write_report(bundle, args.output_dir)
    plot = plot_tradeoff(bundle, Path(args.output_dir) / "tradeoff.png")
    print(f"wrote {markdown}")
    print(f"wrote {plot}")


if __name__ == "__main__":
    main()
