"""Read and write annotation JSONL files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from apdf.annotation.schema import Annotation, AnnotationTask


def read_tasks(path: str | Path) -> Iterator[AnnotationTask]:
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield AnnotationTask.from_dict(json.loads(line))
            except (json.JSONDecodeError, KeyError, ValueError) as exc:
                raise ValueError(f"invalid task on line {line_number} of {path}") from exc


def read_annotations(path: str | Path) -> Iterator[Annotation]:
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield Annotation.from_dict(json.loads(line))
            except (json.JSONDecodeError, KeyError, ValueError) as exc:
                raise ValueError(f"invalid annotation on line {line_number} of {path}") from exc


def write_annotation(handle, annotation: Annotation) -> None:
    handle.write(annotation.to_json() + "\n")


def write_tasks(path: str | Path, tasks: list[AnnotationTask]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for task in tasks:
            handle.write(json.dumps(task.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")
