"""Filter protocol."""

from __future__ import annotations

from typing import Protocol

from apdf.schema import Document, FilterDecision


class Filter(Protocol):
    """A filter maps a document to a keep/drop decision."""

    name: str

    def classify(self, document: Document) -> FilterDecision:
        """Return a decision for one document."""
        ...
