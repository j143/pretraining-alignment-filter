import pytest

from apdf.annotation.agreement import cohen_kappa, compare_annotators
from apdf.annotation.schema import Annotation
from apdf.taxonomy import RiskCategory


def test_perfect_agreement_kappa():
    assert cohen_kappa([True, False, True], [True, False, True]) == 1.0


def test_complete_disagreement_kappa():
    assert cohen_kappa([True, False], [False, True]) == -1.0


def test_kappa_requires_equal_lengths():
    with pytest.raises(ValueError, match="same length"):
        cohen_kappa([True], [True, False])


def test_compare_annotators():
    left = [
        Annotation("d1", "a", (RiskCategory.PROMPT_INJECTION,)),
        Annotation("d2", "a", ()),
        Annotation("d3", "a", (RiskCategory.DATA_POISONING,)),
    ]
    right = [
        Annotation("d1", "b", (RiskCategory.PROMPT_INJECTION,)),
        Annotation("d2", "b", ()),
        Annotation("d3", "b", ()),
    ]
    report = compare_annotators(left, right)
    assert report.documents_compared == 3
    assert report.per_category["prompt_injection"]["kappa"] == 1.0
    assert 0 <= report.macro_kappa <= 1


def test_no_shared_documents_is_rejected():
    with pytest.raises(ValueError, match="no documents"):
        compare_annotators([Annotation("d1", "a")], [Annotation("d2", "b")])
