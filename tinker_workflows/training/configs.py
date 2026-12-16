"""Configuration for math RL training and held-out evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Literal

Loss = Literal["importance_sampling", "ppo", "cispo", "dro", "gspo", "stable_reinforce"]
Target = Literal["mlp", "attn", "unembed"]


@dataclass(frozen=True)
class TrainerConfig:
    model: str
    rank: int
    steps: int = 4
    groups_per_step: int = 8
    group_size: int = 8
    max_tokens: int = 2048
    temperature: float = 1.0
    loss: Loss = "importance_sampling"
    learning_rate: float = 4e-5
    targets: tuple[Target, ...] = ("mlp", "attn", "unembed")
    concurrency: int = 16
    seed: int = 0

    def __post_init__(self) -> None:
        sizes = self.rank, self.steps, self.groups_per_step, self.max_tokens, self.concurrency
        if min(sizes) < 1 or self.group_size < 2 or not self.targets:
            raise ValueError("Use positive run sizes, at least two rollouts per group, and at least one LoRA target.")
        if not 0 < self.learning_rate < float("inf") or not isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("Use a finite positive learning rate and finite nonnegative sampling temperature.")


@dataclass(frozen=True)
class EvalConfig:
    budgets: tuple[int, ...]
    every: int = 1
    temperature: float = 1.0

    def __post_init__(self) -> None:
        if not self.budgets or min(self.budgets) < 1 or self.every < 1:
            raise ValueError("Use positive evaluation budgets and cadence.")
        if not isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("Use a finite nonnegative evaluation temperature.")
