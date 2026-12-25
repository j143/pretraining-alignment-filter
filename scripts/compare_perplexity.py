"""Compare every arm against the baseline with paired bootstrap intervals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from apdf.evaluation.perplexity import paired_bootstrap_delta
from apdf.evaluation.ppl_plots import plot_perplexity_deltas


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True, help="directory of eval_perplexity.py outputs")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--baseline", default="clean")
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    arms = {}
    for path in sorted(Path(args.results_dir).glob("*.json")):
        data = json.loads(path.read_text())
        if "risk" in data:
            arms[data["arm"]] = data
    if args.baseline not in arms:
        raise SystemExit(f"baseline arm {args.baseline!r} not found")
    base = arms[args.baseline]
    rows = []
    for name, data in arms.items():
        if name == args.baseline:
            continue
        delta = paired_bootstrap_delta(
            data["risk"], data["neutral"], base["risk"], base["neutral"], n_boot=args.n_boot
        )
        rows.append({"arm": name, **delta})
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "perplexity_summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    plot_perplexity_deltas(rows, out / "perplexity_deltas.png")
    for row in rows:
        print(row["arm"], "gap_delta", round(row["gap_delta"]["mean"], 4), "neutral_delta", round(row["neutral_delta"]["mean"], 4))


if __name__ == "__main__":
    main()
