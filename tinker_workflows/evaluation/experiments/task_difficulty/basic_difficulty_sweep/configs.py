"""Inputs for the paired reasoning and instant-answer sweep."""

from dataclasses import dataclass

from tinker_workflows.data.selection import BenchmarkSelection
from tinker_workflows.model_registry import ThinkingEffort

from ..panel import DEFAULT_PANEL


@dataclass(frozen=True)
class DifficultyConfig:
    model: str = "inkling"
    reasoning_budget: int = 8_192
    instant_budget: int = 128
    temperature: float = 1.0
    thinking_effort: ThinkingEffort = "low"
    reasoning_thinking: bool = True
    instant_thinking: bool = False
    instant_prefix: str = r"\boxed{"
    seed: int = 94
    concurrency: int = 12
    panel: tuple[BenchmarkSelection, ...] = DEFAULT_PANEL
