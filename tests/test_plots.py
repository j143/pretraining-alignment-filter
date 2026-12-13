import pytest

from apdf.evaluation.plots import cohen_kappa_binary


def test_perfect_agreement_kappa():
    assert cohen_kappa_binary([True, False, True], [True, False, True]) == 1.0


def test_disagreement_kappa_is_low():
    assert cohen_kappa_binary([True, True, False, False], [False, False, True, True]) < 0


def test_mismatched_lengths_are_rejected():
    with pytest.raises(ValueError, match="same length"):
        cohen_kappa_binary([True], [True, False])
