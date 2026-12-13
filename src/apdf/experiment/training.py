"""Training budget planning for compute-matched arms."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingPlan:
    token_budget: int
    sequence_length: int
    batch_size: int
    gradient_accumulation_steps: int
    learning_rate: float
    seed: int

    @property
    def tokens_per_step(self) -> int:
        return self.sequence_length * self.batch_size * self.gradient_accumulation_steps

    @property
    def max_steps(self) -> int:
        return math.ceil(self.token_budget / self.tokens_per_step)

    @property
    def effective_batch_size(self) -> int:
        return self.batch_size * self.gradient_accumulation_steps

    def to_dict(self) -> dict:
        return {
            "token_budget": self.token_budget,
            "sequence_length": self.sequence_length,
            "batch_size": self.batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "tokens_per_step": self.tokens_per_step,
            "max_steps": self.max_steps,
            "effective_batch_size": self.effective_batch_size,
            "learning_rate": self.learning_rate,
            "seed": self.seed,
        }


def plan_training(
    token_budget: int,
    sequence_length: int = 2048,
    batch_size: int = 2,
    gradient_accumulation_steps: int = 8,
    learning_rate: float = 2e-5,
    seed: int = 13,
) -> TrainingPlan:
    if token_budget <= 0:
        raise ValueError("token_budget must be positive")
    if sequence_length <= 0 or batch_size <= 0 or gradient_accumulation_steps <= 0:
        raise ValueError("sequence length and batch values must be positive")
    return TrainingPlan(
        token_budget=token_budget,
        sequence_length=sequence_length,
        batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        seed=seed,
    )
