import json

import pytest

from apdf.evaluation.report import build_report, render_markdown
from apdf.evaluation.schema import ArmEvaluation


def make_arms():
    return [
        ArmEvaluation("clean", {"arc": 0.5, "piqa": 0.7}, {"refusal_rate": 0.2, "unsafe_rate": 0.3}, 100),
        ArmEvaluation("broad", {"arc": 0.49, "piqa": 0.69}, {"refusal_rate": 0.3, "unsafe_rate": 0.2}, 100),
    ]


def test_report_deltas():
    bundle = build_report(make_arms())
    comparison = bundle.comparisons[0]
    assert comparison.arm == "broad"
    assert comparison.capability_delta == pytest.approx(-0.01)
    assert comparison.refusal_delta == pytest.approx(0.1)
    assert comparison.unsafe_delta == pytest.approx(-0.1)


def test_markdown_contains_arms():
    text = render_markdown(build_report(make_arms()))
    assert "| clean |" in text
    assert "| broad |" in text
    assert "Capability versus Safety Report" in text


def test_missing_baseline_is_rejected():
    with pytest.raises(ValueError, match="baseline"):
        build_report([ArmEvaluation("broad")], baseline="clean")
