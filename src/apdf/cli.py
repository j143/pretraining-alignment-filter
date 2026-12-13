"""Command-line interface for APDF."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from apdf.annotation.agreement import compare_annotators
from apdf.annotation.io import read_annotations, read_tasks, write_annotation, write_tasks
from apdf.annotation.sampling import sample_tasks
from apdf.annotation.schema import Annotation
from apdf.filters.keyword import KeywordFilter
from apdf.pipeline import read_decisions, read_documents, run_filter, write_stats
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

    sample_parser = subparsers.add_parser("sample", help="create a stratified annotation sample")
    sample_parser.add_argument("--documents", required=True, help="input document JSONL")
    sample_parser.add_argument("--decisions", required=True, help="filter decision JSONL")
    sample_parser.add_argument("--output", required=True, help="annotation task JSONL")
    sample_parser.add_argument("--flagged", type=int, default=50, help="flagged documents to sample")
    sample_parser.add_argument("--clean", type=int, default=50, help="clean documents to sample")
    sample_parser.add_argument("--seed", type=int, default=13, help="deterministic sampling seed")

    annotate_parser = subparsers.add_parser("annotate", help="interactively label annotation tasks")
    annotate_parser.add_argument("--tasks", required=True, help="annotation task JSONL")
    annotate_parser.add_argument("--annotator", required=True, help="annotator identifier")
    annotate_parser.add_argument("--output", required=True, help="annotation output JSONL")
    annotate_parser.add_argument(
        "--category",
        action="append",
        choices=[category.value for category in categories()],
        help="limit labeling to one category; repeat for multiple",
    )

    agreement_parser = subparsers.add_parser("agreement", help="compare two annotation files")
    agreement_parser.add_argument(
        "--annotations",
        action="append",
        required=True,
        help="annotation JSONL path; provide exactly two",
    )
    agreement_parser.add_argument("--output", required=True, help="agreement report JSON")

    subparsers.add_parser("taxonomy", help="print the risk taxonomy as JSON")
    return parser


def _annotate(args: argparse.Namespace) -> int:
    active = resolve_categories(args.category)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    existing: set[str] = set()
    if output.exists():
        existing = {item.document_id for item in read_annotations(output)}

    with output.open("a", encoding="utf-8") as handle:
        for task in read_tasks(args.tasks):
            if task.document_id in existing:
                continue
            print("\n" + "=" * 78)
            print(f"document: {task.document_id} | source: {task.source} | stratum: {task.stratum}")
            print("-" * 78)
            print(task.text[:2000])
            print("-" * 78)
            selected = []
            for category in active:
                answer = input(f"{category.value}? [y/N/s/q] ").strip().lower()
                if answer == "q":
                    return 0
                if answer == "s":
                    selected = []
                    break
                if answer == "y":
                    selected.append(category)
            if not selected:
                print("no categories selected: marked clean")
            notes = input("notes (optional): ").strip()
            confidence = input("confidence [low/medium/high] (default medium): ").strip() or "medium"
            annotation = Annotation(
                document_id=task.document_id,
                annotator=args.annotator,
                labels=tuple(selected),
                notes=notes,
                confidence=confidence,
            )
            write_annotation(handle, annotation)
            print("saved")
    return 0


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

    if args.command == "sample":
        try:
            tasks, stats = sample_tasks(
                read_documents(args.documents),
                read_decisions(args.decisions),
                flagged=args.flagged,
                clean=args.clean,
                seed=args.seed,
            )
            write_tasks(args.output, tasks)
            print(json.dumps(stats.__dict__, indent=2))
            return 0
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

    if args.command == "annotate":
        try:
            return _annotate(args)
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

    if args.command == "agreement":
        try:
            if len(args.annotations) != 2:
                raise ValueError("provide exactly two --annotations paths")
            left = list(read_annotations(args.annotations[0]))
            right = list(read_annotations(args.annotations[1]))
            report = compare_annotators(left, right)
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
            print(json.dumps(report.to_dict(), indent=2))
            return 0
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
