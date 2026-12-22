"""Calibration settings and records for length-matched arithmetic comparisons."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median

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


def select_panel(samples: list[LengthSample], group: str, size: int) -> tuple[list[int], float]:
    """Choose length quantiles among problems with two correct, uncapped draws."""
    lengths: dict[int, list[int]] = defaultdict(list)
    for sample in samples:
        if sample.group == group and sample.correct and not sample.capped:
            lengths[sample.eval_index].append(sample.completion_tokens)
    eligible = sorted((median(values), index) for index, values in lengths.items() if len(values) >= 2)
    if len(eligible) < size:
        raise ValueError(f"Need {size} eligible {group} problems, found {len(eligible)}.")
    selected = [eligible[int((position + 0.5) * len(eligible) / size)] for position in range(size)]
    return [index for _, index in selected], float(median(length for length, _ in selected))


def interpolate_operations(target: float, pilot_lengths: dict[int, float]) -> int:
    """Interpolate the operation count between observed pilot medians."""
    points = sorted((length, operations) for operations, length in pilot_lengths.items())
    for (low, left), (high, right) in zip(points, points[1:]):
        if low <= target <= high and high > low:
            return round(left + (right - left) * (target - low) / (high - low))
    raise ValueError(f"Target length {target} is outside the pilot range; extend operation_counts.")


def calibrate(config: CalibrationConfig, samples: list[LengthSample]) -> CalibrationResult:
    l5_ids, l5_target = select_panel(samples, "L5", config.panel_size)
    hmmt_ids, hmmt_target = select_panel(samples, "HMMT", config.panel_size)
    pilot_lengths = {
        operations: float(median(
            sample.completion_tokens for sample in samples
            if sample.operations == operations and sample.correct and not sample.capped
        ))
        for operations in config.operation_counts
    }
    return CalibrationResult(
        l1_ids=list(config.l1_ids), l5_ids=l5_ids, hmmt_ids=hmmt_ids,
        short_operations=interpolate_operations(l5_target, pilot_lengths),
        long_operations=interpolate_operations(hmmt_target, pilot_lengths),
        l5_target=l5_target, hmmt_target=hmmt_target, pilot_lengths=pilot_lengths, samples=samples,
    )
