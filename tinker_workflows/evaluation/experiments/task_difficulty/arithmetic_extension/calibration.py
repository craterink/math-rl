"""Calibration settings and records for length-matched arithmetic comparisons."""

import argparse
import asyncio
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path


from tinker_workflows.data.problem import FreeResponseProblem
from tinker_workflows.data.selection import BenchmarkSelection, load_benchmark_panel
from tinker_workflows.experiments.results import ExperimentResult, load_results
from tinker_workflows.experiments.stages import ExperimentStage
from tinker_workflows.model_registry import MODEL_PROFILES

from ..basic_difficulty_sweep.schema import DifficultyResult, results_path
from ..panel import DEFAULT_PANEL
from .problems import extend_arithmetic
from .schema import calibration_path
from ..compute_matching.calibration import interpolate_size, pilot_medians, select_panel
from ..compute_matching.schema import LengthSample
from ..compute_matching.sampling import LengthJob, sample_lengths
from ..compute_matching.configs import SamplingConfig


@dataclass(frozen=True, kw_only=True)
class CalibrationConfig(SamplingConfig):
    seed: int = 94
    panel: tuple[BenchmarkSelection, ...] = DEFAULT_PANEL
    # The original pilot used this fixed panel of integer-answer L1 questions.
    l1_ids: tuple[int, ...] = (404, 79, 172, 187, 374, 262, 449, 457, 387, 474, 148, 447)
    panel_size: int = 12
    operation_counts: tuple[int, ...] = (6, 20, 48, 120, 180, 240)
    repeat_seed: int = 20261220
    pilot_seed: int = 4020000


@dataclass(frozen=True)
class CalibrationInputs:
    config: CalibrationConfig
    baseline: Sequence[DifficultyResult]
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


def calibrate(config: CalibrationConfig, samples: list[LengthSample]) -> CalibrationResult:
    l5_ids, l5_target = select_panel(samples, "L5", config.panel_size)
    hmmt_ids, hmmt_target = select_panel(samples, "HMMT", config.panel_size)
    pilot_lengths = pilot_medians(samples, config.operation_counts)
    return CalibrationResult(
        l1_ids=list(config.l1_ids), l5_ids=l5_ids, hmmt_ids=hmmt_ids,
        short_operations=round(interpolate_size(l5_target, pilot_lengths)),
        long_operations=round(interpolate_size(hmmt_target, pilot_lengths)),
        l5_target=l5_target, hmmt_target=hmmt_target, pilot_lengths=pilot_lengths, samples=samples,
    )


async def execute_calibration(inputs: CalibrationInputs, seed: int) -> list[CalibrationResult]:
    config = inputs.config
    panel = {
        problem.eval_index: (group, problem)
        for group, problem in load_benchmark_panel(config.panel, seed=seed)
        if isinstance(problem, FreeResponseProblem)
    }
    samples = [
        LengthSample(group=row.group, eval_index=row.eval_index, draw=0, extension_size=0,
                     completion_tokens=row.completion_tokens, correct=row.final_correct, capped=row.capped)
        for row in inputs.baseline if row.group in ("L5", "HMMT")
    ]
    candidate_ids = {index for index, (group, _) in panel.items() if group in ("L5", "HMMT")}
    if {sample.eval_index for sample in samples} != candidate_ids or len(samples) != len(candidate_ids):
        raise ValueError("Run the paired difficulty experiment on the configured panel before calibration.")

    jobs = [
        LengthJob(panel[index][0], panel[index][1], 0, draw, config.repeat_seed + index + 10_000 * draw)
        for index in sorted(candidate_ids) for draw in (1, 2)
    ]
    jobs.extend(
        LengthJob("L1", extend_arithmetic(panel[index][1], operations), operations, 0, config.pilot_seed + index)
        for index in config.l1_ids for operations in config.operation_counts
    )
    samples.extend(await sample_lengths(config, jobs, replay=inputs.replay))
    return [calibrate(config, samples)]


CALIBRATION_STAGE = ExperimentStage(
    "arithmetic_calibration", CalibrationResult, execute_calibration,
)

async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_PROFILES, default="inkling")
    parser.add_argument("--baseline", type=Path, help="Path to the scored basic difficulty sweep")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    config = CalibrationConfig(model=args.model)
    baseline = args.baseline or results_path(config.model)
    inputs = CalibrationInputs(config, load_results(baseline, DifficultyResult), replay=args.replay)
    await CALIBRATION_STAGE.run(
        inputs, calibration_path(config.model), seed=config.seed,
        configuration={**asdict(config), "baseline": str(baseline)},
    )


if __name__ == "__main__":
    asyncio.run(main())
