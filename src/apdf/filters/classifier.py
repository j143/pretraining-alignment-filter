"""Filter adapter for a trained risk classifier."""

from __future__ import annotations

from dataclasses import dataclass

from apdf.classifier.model import TfidfRiskClassifier
from apdf.schema import Document, FilterDecision


@dataclass
class ClassifierFilter:
    """Drop a document when any category probability crosses the threshold."""

    model: TfidfRiskClassifier
    threshold: float = 0.5
    name: str = "tfidf-logreg-v1"

    def __post_init__(self) -> None:
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")

    def classify(self, document: Document) -> FilterDecision:
        probabilities = self.model.predict_proba([document.text])[0]
        matched = tuple(
            category
            for category, probability in zip(self.model.categories, probabilities)
            if probability >= self.threshold
        )
        score = float(probabilities.max()) if len(probabilities) else 0.0
        keep = not matched
        return FilterDecision(
            document_id=document.id,
            keep=keep,
            categories=matched,
            matched_terms=(),
            score=score,
            reason="below classifier threshold" if keep else "classifier threshold exceeded",
        )
