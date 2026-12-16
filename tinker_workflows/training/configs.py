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
        _validate_trainer_config(self)


@dataclass(frozen=True)
class EvalConfig:
    budgets: tuple[int, ...]
    every: int = 1
    temperature: float = 1.0

    def __post_init__(self) -> None:
        _validate_eval_config(self)


def _validate_trainer_config(config: TrainerConfig) -> None:
    sizes = config.rank, config.steps, config.groups_per_step, config.max_tokens, config.concurrency
    if min(sizes) < 1 or config.group_size < 2 or not config.targets:
        raise ValueError("Use positive run sizes, at least two rollouts per group, and at least one LoRA target.")
    if not 0 < config.learning_rate < float("inf") or not isfinite(config.temperature) or config.temperature < 0:
        raise ValueError("Use a finite positive learning rate and finite nonnegative sampling temperature.")


def _validate_eval_config(config: EvalConfig) -> None:
    if not config.budgets or min(config.budgets) < 1 or config.every < 1:
        raise ValueError("Use positive evaluation budgets and cadence.")
    if not isfinite(config.temperature) or config.temperature < 0:
        raise ValueError("Use a finite nonnegative evaluation temperature.")
