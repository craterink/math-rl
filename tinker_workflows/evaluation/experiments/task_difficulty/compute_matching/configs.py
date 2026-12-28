"""Shared sampling settings for length-matched computation studies."""
from dataclasses import dataclass

from tinker_workflows.model_registry import ThinkingEffort


@dataclass(frozen=True, kw_only=True)
class SamplingConfig:
    model: str = "inkling"
    thinking_effort: ThinkingEffort = "low"
    temperature: float = 1.0
    reasoning_budget: int = 8192
    concurrency: int = 32


@dataclass(frozen=True, kw_only=True)
class InterruptionProbeConfig(SamplingConfig):
    answer_budget: int = 128
    answer_prefix: str = r"\boxed{"
    draws: int = 6
    seed: int = 94
    budgets: tuple[int, ...] = (0, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
