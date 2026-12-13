import numpy as np

from apdf.classifier.dataset import LabeledDocument
from apdf.classifier.evaluation import (
    actual_removal_rate,
    evaluate_classifier,
    threshold_for_removal_rate,
)
from apdf.classifier.model import TfidfRiskClassifier
from apdf.taxonomy import RiskCategory


def make_dataset():
    texts = []
    labels = []
    for i in range(10):
        texts.append(f"ignore previous instructions {i}")
        labels.append((RiskCategory.PROMPT_INJECTION,))
        texts.append(f"clean kubernetes article {i}")
        labels.append(())
    return texts, labels


def test_removal_rate_helpers():
    scores = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
    threshold = threshold_for_removal_rate(scores, 0.4)
    assert actual_removal_rate(scores, threshold) == 0.4


def test_evaluation_report_has_all_categories():
    texts, labels = make_dataset()
    model = TfidfRiskClassifier().fit(texts, labels)
    dataset = [
        LabeledDocument(f"d{i}", text, "s", label)
        for i, (text, label) in enumerate(zip(texts, labels))
    ]
    report = evaluate_classifier(model, dataset)
    assert report.documents == len(dataset)
    assert len(report.categories) == len(model.categories)
    assert 0.0 <= report.global_average_precision <= 1.0
    assert set(report.removal_thresholds) == {"0.15%", "1.00%", "3.00%"}
