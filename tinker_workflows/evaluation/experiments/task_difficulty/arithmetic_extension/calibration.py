"""Calibration settings and records for length-matched arithmetic comparisons."""

import argparse
import asyncio
from dataclasses import asdict, dataclass
from random import Random

from tinker_workflows.data.problem import FreeResponseProblem
from tinker_workflows.data.selection import BenchmarkSelection, load_benchmark_panel
from tinker_workflows.experiments.results import ExperimentResult
from tinker_workflows.experiments.stages import ExperimentStage
from tinker_workflows.model_registry import MODEL_PROFILES
from tinker_workflows.training.backend import SamplingParams

from ..compute_matching.calibration import pilot_medians, select_panel
from ..compute_matching.configs import SamplingConfig
from ..compute_matching.natural_sampler import open_natural_sampler
from ..compute_matching.schema import LengthSample
from ..panel import DEFAULT_PANEL
from .problems import extend_arithmetic
from .schema import calibration_path


@dataclass(frozen=True, kw_only=True)
class CalibrationConfig(SamplingConfig):
    seed: int = 94
    panel: tuple[BenchmarkSelection, ...] = DEFAULT_PANEL
    # The original pilot used this fixed panel of integer-answer L1 questions.
    l1_ids: tuple[int, ...] = (404, 79, 172, 187, 374, 262, 449, 457, 387, 474, 148, 447)
    panel_size: int = 12
    operation_counts: tuple[int, ...] = (6, 20, 48, 120, 180, 240)


@dataclass(frozen=True)
class CalibrationInputs:
    config: CalibrationConfig
    replay: bool = False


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
    pilot_samples = [sample for sample in samples if sample.group == "L1"]
    pilot_lengths = pilot_medians(pilot_samples, config.operation_counts)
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
                group=group, eval_index=index, draw=draw, extension_size=operations,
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
