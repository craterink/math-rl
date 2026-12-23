"""Configuration for temperature divergence on a fixed difficulty panel."""

from dataclasses import dataclass

from tinker_workflows.data.selection import BenchmarkSelection
from tinker_workflows.model_registry import ThinkingEffort

from ..panel import DEFAULT_PANEL


@dataclass(frozen=True)
class TemperatureConfig:
    model: str = "inkling"
    thinking_effort: ThinkingEffort = "low"
    panel: tuple[BenchmarkSelection, ...] = DEFAULT_PANEL
    seed: int = 94
    sweep_seed: int = 20261220
    reasoning_budget: int = 8192
    block_size: int = 4096
    concurrency: int = 48
    temperatures: tuple[float, ...] = (.7, 1., 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.)
    extra_temperatures: tuple[float, ...] = (2.2, 2.4, 2.6)
    extra_groups: tuple[str, ...] = ("L1", "L2", "L3")
