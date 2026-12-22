"""Configurations shared by the Inkling task-difficulty experiments."""

from dataclasses import dataclass

from tinker_workflows.data.selection import BenchmarkSelection
from tinker_workflows.tinker_models import INKLING_2_MINI_FREE, ModelConfiguration


from ..panel import DEFAULT_PANEL


@dataclass(frozen=True)
class InklingExperimentConfig:
    model: ModelConfiguration = INKLING_2_MINI_FREE
    instant_budget: int = 128
    temperature: float = 1.0
    reasoning_effort: str = "minimal"
    instant_prefix: str = r"\boxed{"
    seed: int = 94
    concurrency: int = 12
    panel: tuple[BenchmarkSelection, ...] = DEFAULT_PANEL
