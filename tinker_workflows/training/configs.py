"""Configuration for math RL training and held-out evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Literal

from tinker.types import AdamOptimizerConfig, AdamParams, OptimizerConfig, OptimParams

from tinker_workflows.training.rl_loss import Loss, RLLoss

Target = Literal["mlp", "attn", "unembed"]
ThinkingMode = Literal["default", "on", "off"]


@dataclass(frozen=True)
class OptimizerSettings:
    algorithm: OptimizerConfig = field(default_factory=AdamOptimizerConfig)
    params: OptimParams = field(default_factory=lambda: AdamParams(learning_rate=4e-5))

    def __post_init__(self) -> None:
        _validate_optimizer_settings(self)


@dataclass(frozen=True)
class TinkerBackendConfig:
    model: str
    rank: int
    loss: Loss | RLLoss = "importance_sampling"
    optimizer: OptimizerSettings = field(default_factory=OptimizerSettings)
    targets: tuple[Target, ...] = ("mlp", "attn", "unembed")
    concurrency: int = 16
    seed: int = 0

    def __post_init__(self) -> None:
        _validate_tinker_config(self)


@dataclass(frozen=True)
class TrainerConfig:
    steps: int = 4
    groups_per_step: int = 8
    group_size: int = 8
    max_tokens: int = 2048
    temperature: float = 1.0
    seed: int = 0
    top_p: float = 1.0
    top_k: int = -1
    thinking: ThinkingMode = "default"

    def __post_init__(self) -> None:
        _validate_trainer_config(self)


@dataclass(frozen=True)
class EvalConfig:
    max_tokens: int
    every: int = 1
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1

    def __post_init__(self) -> None:
        _validate_eval_config(self)


def _validate_tinker_config(config: TinkerBackendConfig) -> None:
    if min(config.rank, config.concurrency) < 1 or not config.targets:
        raise ValueError("Use positive rank and concurrency and at least one LoRA target.")


def _validate_trainer_config(config: TrainerConfig) -> None:
    sizes = config.steps, config.groups_per_step, config.max_tokens
    if min(sizes) < 1 or config.group_size < 2:
        raise ValueError("Use positive run sizes and at least two rollouts per group.")
    if not isfinite(config.temperature) or config.temperature < 0:
        raise ValueError("Use a finite nonnegative sampling temperature.")
    _validate_sampling_filters(config.top_p, config.top_k)


def _validate_eval_config(config: EvalConfig) -> None:
    if config.max_tokens < 1 or config.every < 1:
        raise ValueError("Use a positive evaluation token cap and cadence.")
    if not isfinite(config.temperature) or config.temperature < 0:
        raise ValueError("Use a finite nonnegative evaluation temperature.")
    _validate_sampling_filters(config.top_p, config.top_k)


def _validate_sampling_filters(top_p: float, top_k: int) -> None:
    if not 0 < top_p <= 1 or (top_k != -1 and top_k < 1):
        raise ValueError("Use 0 < top-p <= 1 and a positive top-k or -1 for unlimited.")


def _validate_optimizer_settings(settings: OptimizerSettings) -> None:
    params = settings.params
    family = "adamw" if isinstance(params, AdamParams) else params.type
    if family != settings.algorithm.type:
        raise ValueError("Optimizer parameters must match the selected optimizer.")
    learning_rate = getattr(params, "learning_rate", None)
    if learning_rate is not None and not 0 < learning_rate < float("inf"):
        raise ValueError("Use a finite positive learning rate.")
