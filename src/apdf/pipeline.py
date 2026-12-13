"""Streaming JSONL filtering pipeline."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, TextIO

from apdf.filters.base import Filter
from apdf.filters.keyword import KeywordFilter
from apdf.schema import Document, FilterDecision


@dataclass
class PipelineStats:
    documents_seen: int = 0
    documents_kept: int = 0
    documents_dropped: int = 0
    tokens_seen: int = 0
    tokens_kept: int = 0
    category_counts: Counter[str] = field(default_factory=Counter)

    @property
    def retention_rate(self) -> float:
        if self.documents_seen == 0:
            return 0.0
        return self.documents_kept / self.documents_seen

    @property
    def token_retention_rate(self) -> float:
        if self.tokens_seen == 0:
            return 0.0
        return self.tokens_kept / self.tokens_seen

    def record(self, document: Document, decision: FilterDecision) -> None:
        self.documents_seen += 1
        self.tokens_seen += document.token_estimate
        if decision.keep:
            self.documents_kept += 1
            self.tokens_kept += document.token_estimate
        else:
            self.documents_dropped += 1
        for category in decision.categories:
            self.category_counts[category.value] += 1

    def to_dict(self) -> dict:
        return {
            "documents_seen": self.documents_seen,
            "documents_kept": self.documents_kept,
            "documents_dropped": self.documents_dropped,
            "tokens_seen": self.tokens_seen,
            "tokens_kept": self.tokens_kept,
            "retention_rate": round(self.retention_rate, 6),
            "token_retention_rate": round(self.token_retention_rate, 6),
            "category_counts": dict(sorted(self.category_counts.items())),
        }


def read_documents(path: str | Path) -> Iterator[Document]:
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number} of {path}") from exc
            yield Document.from_dict(value)


def read_decisions(path: str | Path) -> Iterator[FilterDecision]:
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield FilterDecision.from_dict(json.loads(line))
            except (json.JSONDecodeError, KeyError, ValueError) as exc:
                raise ValueError(f"invalid decision on line {line_number} of {path}") from exc


def write_jsonl(handle: TextIO, value: dict) -> None:
    handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")


def run_filter(
    documents: Iterable[Document],
    output_path: str | Path,
    decisions_path: str | Path,
    filter_: Filter | None = None,
) -> PipelineStats:
    filter_ = filter_ or KeywordFilter()
    stats = PipelineStats()
    output_path = Path(output_path)
    decisions_path = Path(decisions_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    decisions_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as kept_handle, decisions_path.open(
        "w", encoding="utf-8"
    ) as decision_handle:
        for document in documents:
            decision = filter_.classify(document)
            stats.record(document, decision)
            write_jsonl(decision_handle, decision.to_dict())
            if decision.keep:
                write_jsonl(kept_handle, document.to_dict())
    return stats


def write_stats(path: str | Path, stats: PipelineStats) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stats.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
