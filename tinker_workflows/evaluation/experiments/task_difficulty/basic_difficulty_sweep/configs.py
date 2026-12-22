"""Inputs for the paired reasoning and instant-answer sweep."""

from dataclasses import dataclass

from tinker_workflows.data.selection import BenchmarkSelection

from ..panel import DEFAULT_PANEL


@dataclass(frozen=True)
class DifficultyConfig:
    model: str = "inkling"
    reasoning_budget: int = 8_192
    instant_budget: int = 128
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    instant_prefix: str = r"\boxed{"
    seed: int = 94
    concurrency: int = 12
    panel: tuple[BenchmarkSelection, ...] = DEFAULT_PANEL
