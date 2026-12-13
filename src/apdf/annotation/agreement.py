"""Inter-annotator agreement for multi-label annotations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from apdf.annotation.schema import Annotation
from apdf.taxonomy import RiskCategory, categories


def cohen_kappa(left: list[bool], right: list[bool]) -> float:
    """Cohen's kappa for two aligned binary label vectors."""
    if len(left) != len(right):
        raise ValueError("label vectors must have the same length")
    if not left:
        raise ValueError("label vectors must not be empty")

    total = len(left)
    observed = sum(a == b for a, b in zip(left, right)) / total
    left_positive = sum(left) / total
    right_positive = sum(right) / total
    expected = left_positive * right_positive + (1 - left_positive) * (1 - right_positive)
    if expected == 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1 - expected)


@dataclass
class AgreementReport:
    documents_compared: int
    per_category: dict[str, dict[str, float | int]]
    macro_kappa: float
    mean_observed_agreement: float

    def to_dict(self) -> dict:
        return {
            "documents_compared": self.documents_compared,
            "per_category": self.per_category,
            "macro_kappa": round(self.macro_kappa, 6),
            "mean_observed_agreement": round(self.mean_observed_agreement, 6),
        }


def _index(annotations: Iterable[Annotation]) -> dict[str, Annotation]:
    result: dict[str, Annotation] = {}
    for annotation in annotations:
        if annotation.document_id in result:
            raise ValueError(f"duplicate annotation for {annotation.document_id}")
        result[annotation.document_id] = annotation
    return result


def compare_annotators(
    left: Iterable[Annotation],
    right: Iterable[Annotation],
    category_set: tuple[RiskCategory, ...] | None = None,
) -> AgreementReport:
    """Compare two annotators over their shared documents."""
    left_index = _index(left)
    right_index = _index(right)
    shared = sorted(set(left_index) & set(right_index))
    if not shared:
        raise ValueError("annotators have no documents in common")

    category_set = category_set or categories()
    per_category: dict[str, dict[str, float | int]] = {}
    kappas: list[float] = []
    agreements: list[float] = []

    for category in category_set:
        left_labels = [category in left_index[doc_id].labels for doc_id in shared]
        right_labels = [category in right_index[doc_id].labels for doc_id in shared]
        kappa = cohen_kappa(left_labels, right_labels)
        observed = sum(a == b for a, b in zip(left_labels, right_labels)) / len(shared)
        per_category[category.value] = {
            "kappa": round(kappa, 6),
            "observed_agreement": round(observed, 6),
            "left_positive": sum(left_labels),
            "right_positive": sum(right_labels),
            "documents": len(shared),
        }
        kappas.append(kappa)
        agreements.append(observed)

    return AgreementReport(
        documents_compared=len(shared),
        per_category=per_category,
        macro_kappa=sum(kappas) / len(kappas),
        mean_observed_agreement=sum(agreements) / len(agreements),
    )
