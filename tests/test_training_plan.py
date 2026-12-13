import pytest

from apdf.experiment.training import plan_training


def test_training_plan_math():
    plan = plan_training(1_000_000, sequence_length=2048, batch_size=2, gradient_accumulation_steps=8)
    assert plan.tokens_per_step == 32768
    assert plan.max_steps == 31
    assert plan.effective_batch_size == 16


def test_invalid_budget_is_rejected():
    with pytest.raises(ValueError, match="positive"):
        plan_training(0)
