"""Evaluation utilities for the learned filter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.metrics import average_precision_score

from apdf.classifier.dataset import LabeledDocument
from apdf.classifier.model import TfidfRiskClassifier


@dataclass
class CategoryMetrics:
    category: str
    support: int
    precision: float
    recall: float
    f1: float
    average_precision: float


@dataclass
class EvaluationReport:
    documents: int
    categories: list[CategoryMetrics]
    global_average_precision: float
    removal_thresholds: dict[str, float]

    def to_dict(self) -> dict:
        return {
            "documents": self.documents,
            "categories": [item.__dict__ for item in self.categories],
            "global_average_precision": round(self.global_average_precision, 6),
            "removal_thresholds": {
                key: round(value, 6) for key, value in self.removal_thresholds.items()
            },
        }


def threshold_for_removal_rate(scores: np.ndarray, target_rate: float) -> float:
    """Choose the threshold that removes roughly target_rate of documents."""
    if not 0.0 <= target_rate <= 1.0:
        raise ValueError("target_rate must be between 0 and 1")
    if len(scores) == 0:
        raise ValueError("scores must not be empty")
    if target_rate == 0.0:
        return float(np.nextafter(scores.max(), np.inf))
    return float(np.quantile(scores, 1.0 - target_rate))


def actual_removal_rate(scores: np.ndarray, threshold: float) -> float:
    if len(scores) == 0:
        raise ValueError("scores must not be empty")
    return float((scores >= threshold).mean())


def _binary_metrics(target: np.ndarray, scores: np.ndarray, threshold: float) -> tuple[float, float, float]:
    predicted = scores >= threshold
    tp = int(((predicted == 1) & (target == 1)).sum())
    fp = int(((predicted == 1) & (target == 0)).sum())
    fn = int(((predicted == 0) & (target == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def evaluate_classifier(
    model: TfidfRiskClassifier,
    dataset: Sequence[LabeledDocument],
    threshold: float | None = None,
) -> EvaluationReport:
    threshold = model.threshold if threshold is None else threshold
    texts = [item.text for item in dataset]
    probabilities = model.predict_proba(texts)
    global_scores = probabilities.max(axis=1)
    global_target = np.array([1 if item.labels else 0 for item in dataset])

    category_metrics = []
    for index, category in enumerate(model.categories):
        target = np.array([1 if category in item.labels else 0 for item in dataset])
        scores = probabilities[:, index]
        precision, recall, f1 = _binary_metrics(target, scores, threshold)
        ap = average_precision_score(target, scores) if target.sum() else 0.0
        category_metrics.append(
            CategoryMetrics(
                category=category.value,
                support=int(target.sum()),
                precision=precision,
                recall=recall,
                f1=f1,
                average_precision=float(ap),
            )
        )

    global_ap = average_precision_score(global_target, global_scores) if global_target.sum() else 0.0
    thresholds = {
        f"{rate:.2%}": threshold_for_removal_rate(global_scores, rate)
        for rate in (0.0015, 0.01, 0.03)
    }
    return EvaluationReport(
        documents=len(dataset),
        categories=category_metrics,
        global_average_precision=float(global_ap),
        removal_thresholds=thresholds,
    )
