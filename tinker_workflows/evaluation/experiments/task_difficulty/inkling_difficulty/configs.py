"""Configurations shared by the Inkling task-difficulty experiments."""

from dataclasses import dataclass

from tinker_workflows.data.selection import BenchmarkSelection
from tinker_workflows.tinker_models import INKLING_2_MINI_FREE, ModelConfiguration


@dataclass(frozen=True)
class InklingExperimentConfig:
    model: ModelConfiguration = INKLING_2_MINI_FREE
    instant_budget: int = 128
    temperature: float = 1.0
    reasoning_effort: str | None = "minimal"
    instant_prefix: str = r"\boxed{"
    seed: int = 94
    concurrency: int = 12
    panel: tuple[BenchmarkSelection, ...] = (
        *(BenchmarkSelection("math500", f"L{level}", level=level, sample_size=25) for level in range(1, 6)),
        BenchmarkSelection("aime2026", "AIME", index_offset=6000),
        BenchmarkSelection("hmmt_feb2026", "HMMT", index_offset=7000),
    )



@dataclass(frozen=True)
class DifficultyConfig(InklingExperimentConfig):
    reasoning_budget: int = 8_192
