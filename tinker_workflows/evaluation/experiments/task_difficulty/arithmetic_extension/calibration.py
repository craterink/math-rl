"""Calibration settings and records for length-matched arithmetic comparisons."""

from collections.abc import Sequence
from dataclasses import dataclass

from tinker_workflows.data.selection import BenchmarkSelection
from tinker_workflows.experiments.results import ExperimentResult
from tinker_workflows.model_registry import ThinkingEffort

from ..basic_difficulty_sweep.schema import DifficultyResult
from ..panel import DEFAULT_PANEL


@dataclass(frozen=True)
class CalibrationConfig:
    model: str = "inkling"
    thinking_effort: ThinkingEffort = "low"
    temperature: float = 1.0
    seed: int = 94
    panel: tuple[BenchmarkSelection, ...] = DEFAULT_PANEL
    # The original pilot used this fixed panel of integer-answer L1 questions.
    l1_ids: tuple[int, ...] = (404, 79, 172, 187, 374, 262, 449, 457, 387, 474, 148, 447)
    panel_size: int = 12
    operation_counts: tuple[int, ...] = (6, 20, 48, 120, 180, 240)
    reasoning_budget: int = 8192
    block_size: int = 4096
    repeat_seed: int = 20261220
    pilot_seed: int = 4020000
    concurrency: int = 32


@dataclass(frozen=True)
class CalibrationInputs:
    config: CalibrationConfig
    baseline: Sequence[DifficultyResult]
    replay: bool = False


class LengthSample(ExperimentResult):
    group: str
    eval_index: int
    draw: int
    operations: int
    completion_tokens: int
    correct: bool
    capped: bool


class CalibrationResult(ExperimentResult):
    l1_ids: list[int]
    l5_ids: list[int]
    hmmt_ids: list[int]
    short_operations: int
    long_operations: int
    l5_target: float
    hmmt_target: float
    pilot_lengths: dict[int, float]
    samples: list[LengthSample]
