"""Deterministic keyword and regex baseline filter."""

from __future__ import annotations

import re
from dataclasses import dataclass

from apdf.schema import Document, FilterDecision
from apdf.taxonomy import DEFAULT_TAXONOMY, RiskCategory, RiskDefinition


@dataclass
class KeywordFilter:
    """Recall-first baseline that drops a document on any taxonomy match."""

    name: str = "keyword-baseline-v1"
    taxonomy: tuple[RiskDefinition, ...] = DEFAULT_TAXONOMY
    active_categories: tuple[RiskCategory, ...] | None = None

    def __post_init__(self) -> None:
        active = self.active_categories
        if active is None:
            active = tuple(item.category for item in self.taxonomy)
        active_set = set(active)
        self._compiled = tuple(
            (
                item.category,
                tuple(re.compile(pattern, re.IGNORECASE) for pattern in item.patterns),
            )
            for item in self.taxonomy
            if item.category in active_set
        )

    def classify(self, document: Document) -> FilterDecision:
        matched_categories: list[RiskCategory] = []
        matched_terms: list[str] = []

        for category, patterns in self._compiled:
            category_hit = False
            for pattern in patterns:
                match = pattern.search(document.text)
                if match:
                    category_hit = True
                    matched_terms.append(match.group(0))
            if category_hit:
                matched_categories.append(category)

        keep = not matched_categories
        score = 0.0 if keep else min(1.0, 0.5 + 0.1 * len(matched_categories))
        reason = "clean" if keep else "matched alignment-risk taxonomy"
        return FilterDecision(
            document_id=document.id,
            keep=keep,
            categories=tuple(matched_categories),
            matched_terms=tuple(dict.fromkeys(matched_terms)),
            score=score,
            reason=reason,
        )
