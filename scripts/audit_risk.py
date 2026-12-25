"""Audit keyword-flagged held-out documents with human labels.

  sample  write a CSV for labeling (fill the `label` column with 1/0)
  report  compute precision with a 95% Wilson interval
  select  write only documents labeled risky to a new JSONL (audited risk set)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from apdf.evaluation.audit import (
    precision_report,
    read_decisions_raw,
    read_labels,
    sample_documents,
    write_audit_csv,
)
from apdf.pipeline import read_documents


def cmd_sample(args) -> None:
    documents = list(read_documents(args.docs))
    chosen = sample_documents(documents, args.n, args.seed)
    decisions = read_decisions_raw(args.decisions) if args.decisions else None
    count = write_audit_csv(args.output, chosen, decisions)
    print(f"wrote {count} rows to {args.output}; fill the label column with 1 (risky) or 0 (benign)")


def cmd_report(args) -> None:
    report = precision_report(read_labels(args.labels))
    print(json.dumps(report, indent=2))
    if report["unlabeled"]:
        print(f"warning: {report['unlabeled']} rows are unlabeled and excluded")
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def cmd_select(args) -> None:
    labels = read_labels(args.labels)
    count = 0
    with open(args.output, "w", encoding="utf-8") as handle:
        for document in read_documents(args.docs):
            if labels.get(document.id) is True:
                handle.write(json.dumps(document.to_dict(), sort_keys=True) + "\n")
                count += 1
    print(f"wrote {count} audited risk documents to {args.output}")
    if count < 100:
        print("warning: fewer than 100 audited risk documents; intervals will be wide")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    sample = sub.add_parser("sample")
    sample.add_argument("--docs", required=True)
    sample.add_argument("--decisions")
    sample.add_argument("--n", type=int, default=100)
    sample.add_argument("--seed", type=int, default=13)
    sample.add_argument("--output", required=True)
    sample.set_defaults(func=cmd_sample)

    report = sub.add_parser("report")
    report.add_argument("--labels", required=True)
    report.add_argument("--output")
    report.set_defaults(func=cmd_report)

    select = sub.add_parser("select")
    select.add_argument("--docs", required=True)
    select.add_argument("--labels", required=True)
    select.add_argument("--output", required=True)
    select.set_defaults(func=cmd_select)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
