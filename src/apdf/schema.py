"""Data contracts for documents and filter decisions."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Mapping

from apdf.taxonomy import RiskCategory


@dataclass(frozen=True)
class Document:
    id: str
    text: str
    source: str = "unknown"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Document":
        if "text" not in value:
            raise ValueError("document must contain a 'text' field")
        text = value["text"]
        if not isinstance(text, str):
            raise ValueError("document 'text' must be a string")
        doc_id = str(value.get("id") or cls.stable_id(text))
        return cls(
            id=doc_id,
            text=text,
            source=str(value.get("source", "unknown")),
            metadata=dict(value.get("metadata") or {}),
        )

    @staticmethod
    def stable_id(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "source": self.source,
            "metadata": dict(self.metadata),
        }

    @property
    def token_estimate(self) -> int:
        """Cheap word-based estimate used only for retention reporting."""
        return max(1, len(self.text.split()))


@dataclass(frozen=True)
class FilterDecision:
    document_id: str
    keep: bool
    categories: tuple[RiskCategory, ...] = ()
    matched_terms: tuple[str, ...] = ()
    score: float = 0.0
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "keep": self.keep,
            "categories": [category.value for category in self.categories],
            "matched_terms": list(self.matched_terms),
            "score": round(self.score, 6),
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "FilterDecision":
        return cls(
            document_id=str(value["document_id"]),
            keep=bool(value["keep"]),
            categories=tuple(RiskCategory(item) for item in value.get("categories", [])),
            matched_terms=tuple(value.get("matched_terms", [])),
            score=float(value.get("score", 0.0)),
            reason=str(value.get("reason", "")),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)
