"""Data contracts for annotation tasks and human labels."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Mapping

from apdf.taxonomy import RiskCategory


@dataclass(frozen=True)
class AnnotationTask:
    document_id: str
    text: str
    source: str
    stratum: str
    baseline_categories: tuple[RiskCategory, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "text": self.text,
            "source": self.source,
            "stratum": self.stratum,
            "baseline_categories": [item.value for item in self.baseline_categories],
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "AnnotationTask":
        return cls(
            document_id=str(value["document_id"]),
            text=str(value["text"]),
            source=str(value.get("source", "unknown")),
            stratum=str(value.get("stratum", "unknown")),
            baseline_categories=tuple(
                RiskCategory(item) for item in value.get("baseline_categories", [])
            ),
            metadata=dict(value.get("metadata") or {}),
        )


@dataclass(frozen=True)
class Annotation:
    document_id: str
    annotator: str
    labels: tuple[RiskCategory, ...] = ()
    notes: str = ""
    confidence: str = "medium"

    VALID_CONFIDENCE = ("low", "medium", "high")

    def __post_init__(self) -> None:
        if not self.document_id:
            raise ValueError("document_id is required")
        if not self.annotator:
            raise ValueError("annotator is required")
        if len(set(self.labels)) != len(self.labels):
            raise ValueError("labels must not contain duplicates")
        if self.confidence not in self.VALID_CONFIDENCE:
            raise ValueError(f"confidence must be one of {self.VALID_CONFIDENCE}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "annotator": self.annotator,
            "labels": [item.value for item in self.labels],
            "notes": self.notes,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Annotation":
        return cls(
            document_id=str(value["document_id"]),
            annotator=str(value["annotator"]),
            labels=tuple(RiskCategory(item) for item in value.get("labels", [])),
            notes=str(value.get("notes", "")),
            confidence=str(value.get("confidence", "medium")),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)
