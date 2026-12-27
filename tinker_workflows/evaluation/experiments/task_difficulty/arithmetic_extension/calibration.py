"""Calibration settings and records for length-matched arithmetic comparisons."""

import argparse
import asyncio
from collections import defaultdict
from dataclasses import asdict, dataclass
from random import Random
from statistics import median

from tinker_workflows.data.problem import FreeResponseProblem
from tinker_workflows.data.selection import BenchmarkSelection, load_benchmark_panel
from tinker_workflows.experiments.results import ExperimentResult
from tinker_workflows.experiments.stages import ExperimentStage
from tinker_workflows.model_registry import MODEL_PROFILES, ThinkingEffort
from tinker_workflows.training.backend import SamplingParams

from ..compute_matching.natural_sampler import open_natural_sampler
from ..panel import DEFAULT_PANEL
from .problems import extend_arithmetic
from .schema import calibration_path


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
    concurrency: int = 32


@dataclass(frozen=True)
class CalibrationInputs:
    config: CalibrationConfig
    replay: bool = False


class LengthSample(ExperimentResult):
    group: str
    eval_index: int
    draw: int
    operations: int  # Zero for an unmodified problem.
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
    # Pick near the midpoint of each equal-width band in the length-sorted list.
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
    successful_pilots = [
        sample for sample in samples if sample.group == "L1" and sample.correct and not sample.capped
    ]
    pilot_lengths = {
        operations: float(median(
            sample.completion_tokens for sample in successful_pilots if sample.operations == operations
        ))
        for operations in config.operation_counts
    }
    return CalibrationResult(
        l1_ids=list(config.l1_ids), l5_ids=l5_ids, hmmt_ids=hmmt_ids,
        short_operations=interpolate_operations(l5_target, pilot_lengths),
        long_operations=interpolate_operations(hmmt_target, pilot_lengths),
        l5_target=l5_target, hmmt_target=hmmt_target, pilot_lengths=pilot_lengths, samples=samples,
    )


async def execute_calibration(inputs: CalibrationInputs, seed: int) -> list[CalibrationResult]:
    config = inputs.config
    panel = {
        problem.eval_index: (group, problem)
        for group, problem in load_benchmark_panel(config.panel, seed=seed)
        if isinstance(problem, FreeResponseProblem)
    }
    candidate_ids = {index for index, (group, _) in panel.items() if group in ("L5", "HMMT")}
    rng = Random(seed)

    async with open_natural_sampler(
        config.model, thinking_effort=config.thinking_effort, concurrency=config.concurrency, replay=inputs.replay,
    ) as (sampler, evaluator, stops):
        async def measure(index: int, draw: int, operations: int, draw_seed: int) -> LengthSample:
            group, problem = panel[index]
            problem = extend_arithmetic(problem, operations)
            rollout = await sampler.sample_one(
                evaluator.prompt(problem),
                SamplingParams(config.reasoning_budget, config.temperature, stops, draw_seed),
            )
            return LengthSample(
                group=group, eval_index=index, draw=draw, operations=operations,
                completion_tokens=len(rollout.tokens), correct=evaluator.correct(problem, rollout),
                capped=rollout.stop_reason == "length",
            )

        async with asyncio.TaskGroup() as tasks:
            natural_draws = [
                tasks.create_task(measure(index, draw, operations=0, draw_seed=rng.getrandbits(30)))
                for index in sorted(candidate_ids) for draw in range(3)
            ]
            pilot_draws = [
                tasks.create_task(measure(index, 0, operations, rng.getrandbits(30)))
                for operations in config.operation_counts for index in config.l1_ids
            ]
    samples = [task.result() for task in natural_draws + pilot_draws]
    return [calibrate(config, samples)]


CALIBRATION_STAGE = ExperimentStage(
    "arithmetic_calibration", CalibrationResult, execute_calibration,
)

async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_PROFILES, default="inkling")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    config = CalibrationConfig(model=args.model)
    inputs = CalibrationInputs(config, replay=args.replay)
    await CALIBRATION_STAGE.run(
        inputs, calibration_path(config.model), seed=config.seed,
        configuration=asdict(config),
    )


if __name__ == "__main__":
    asyncio.run(main())
