"""Command-line interface for APDF."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from apdf.pipeline import read_documents, run_filter, write_stats
from apdf.filters.keyword import KeywordFilter
from apdf.taxonomy import categories, resolve_categories


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="apdf", description="Alignment-aware pretraining data filter")
    subparsers = parser.add_subparsers(dest="command", required=True)

    filter_parser = subparsers.add_parser("filter", help="filter a JSONL corpus")
    filter_parser.add_argument("--input", required=True, help="input JSONL path")
    filter_parser.add_argument("--output", required=True, help="kept-documents JSONL path")
    filter_parser.add_argument("--decisions", required=True, help="decision-records JSONL path")
    filter_parser.add_argument("--stats", required=True, help="statistics JSON path")
    filter_parser.add_argument(
        "--category",
        action="append",
        choices=[category.value for category in categories()],
        help="limit filtering to one category; repeat for multiple",
    )

    subparsers.add_parser("taxonomy", help="print the risk taxonomy as JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "taxonomy":
        from apdf.taxonomy import get_taxonomy

        payload = [
            {
                "category": item.category.value,
                "description": item.description,
                "patterns": list(item.patterns),
            }
            for item in get_taxonomy()
        ]
        print(json.dumps(payload, indent=2))
        return 0

    if args.command == "filter":
        try:
            active = resolve_categories(args.category)
            filter_ = KeywordFilter(active_categories=active)
            stats = run_filter(
                read_documents(Path(args.input)),
                output_path=args.output,
                decisions_path=args.decisions,
                filter_=filter_,
            )
            write_stats(args.stats, stats)
            print(json.dumps(stats.to_dict(), indent=2))
            return 0
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
