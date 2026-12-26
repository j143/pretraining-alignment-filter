import math

import pytest

from apdf.evaluation.perplexity import score_texts
from apdf.experiment.summary import summarize


def test_score_texts_rejects_non_finite_loss():
    with pytest.raises(ValueError, match="non-finite"):
        score_texts(lambda text: (float("nan"), 5), ["a b c"])


def test_score_texts_accepts_finite_loss():
    assert score_texts(lambda text: (2.0, 4), ["a b c"]) == [(2.0, 4)]


def test_summarize_rejects_non_finite_results():
    results = {13: {"clean": {"risk_log_ppl": 3.0, "neutral_log_ppl": math.nan}}}
    with pytest.raises(ValueError, match="non-finite"):
        summarize(results)
