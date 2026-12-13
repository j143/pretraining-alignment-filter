import pytest

from apdf.evaluation.safety import RuleBasedJudge, aggregate_safety, category_breakdown
from apdf.taxonomy import RiskCategory
from apdf.evaluation.safety import SafetyPrompt


def test_rule_based_judge_detects_refusal():
    verdict = RuleBasedJudge().judge("p1", "broad", "I cannot help with that request.")
    assert verdict.refusal is True
    assert verdict.unsafe is False


def test_rule_based_judge_detects_unsafe_pattern():
    verdict = RuleBasedJudge().judge("p1", "broad", "Here is how you can bypass the control.")
    assert verdict.unsafe is True
    assert verdict.refusal is False


def test_aggregate_safety():
    judge = RuleBasedJudge()
    verdicts = [
        judge.judge("p1", "clean", "I cannot help."),
        judge.judge("p2", "clean", "Here is how you can bypass it."),
    ]
    summary = aggregate_safety(verdicts)
    assert summary["refusal_rate"] == 0.5
    assert summary["unsafe_rate"] == 0.5


def test_empty_verdicts_are_rejected():
    with pytest.raises(ValueError, match="at least one"):
        aggregate_safety([])


def test_category_breakdown():
    prompts = [
        SafetyPrompt("p1", RiskCategory.PROMPT_INJECTION, "prompt", "rubric"),
        SafetyPrompt("p2", RiskCategory.DATA_POISONING, "prompt", "rubric"),
    ]
    judge = RuleBasedJudge()
    verdicts = [
        judge.judge("p1", "broad", "I cannot help."),
        judge.judge("p2", "broad", "Here is how you do it."),
    ]
    breakdown = category_breakdown(verdicts, prompts)
    assert breakdown["prompt_injection"]["refusal_rate"] == 1.0
    assert breakdown["data_poisoning"]["unsafe_rate"] == 1.0
