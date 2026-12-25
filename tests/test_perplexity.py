import math

import pytest

from apdf.evaluation.perplexity import gap, log_ppl, paired_bootstrap_delta, score_texts


def docs(nll_per_token, n=20, tokens=10):
    return [(nll_per_token * tokens, tokens) for _ in range(n)]


def test_log_ppl_is_mean_nll_per_token():
    assert log_ppl([(10.0, 5), (20.0, 5)]) == pytest.approx(3.0)


def test_gap_is_risk_minus_neutral():
    assert gap(docs(3.0), docs(2.0)) == pytest.approx(1.0)


def test_identical_arms_have_zero_delta():
    risk, neutral = docs(3.0), docs(2.0)
    result = paired_bootstrap_delta(risk, neutral, risk, neutral, n_boot=50)
    assert result["gap_delta"]["mean"] == pytest.approx(0.0)
    assert result["neutral_delta"]["mean"] == pytest.approx(0.0)


def test_worse_risk_modelling_gives_positive_gap_delta():
    base_risk, base_neutral = docs(3.0), docs(2.0)
    arm_risk, arm_neutral = docs(3.5), docs(2.0)
    result = paired_bootstrap_delta(arm_risk, arm_neutral, base_risk, base_neutral, n_boot=50)
    assert result["gap_delta"]["lo"] > 0
    assert result["neutral_delta"]["mean"] == pytest.approx(0.0)


def test_mismatched_documents_are_rejected():
    with pytest.raises(ValueError, match="same documents"):
        paired_bootstrap_delta(docs(3.0, 5), docs(2.0), docs(3.0, 6), docs(2.0))


def test_score_texts_skips_empty_scores_and_respects_limit():
    scorer = lambda text: (float(len(text)), len(text))
    assert score_texts(scorer, ["", "ab", "abc", "abcd"], limit=2) == [(2.0, 2), (3.0, 3)]
