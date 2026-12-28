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

from ..panel import DEFAULT_PANEL
from .problems import extend_arithmetic
from .schema import calibration_path
from ..compute_matching.calibration import interpolate_size, pilot_medians, select_panel
from ..compute_matching.schema import LengthSample
from ..compute_matching.sampling import LengthJob, sample_lengths
from ..compute_matching.configs import SamplingConfig
from ..compute_matching.extensions import ArithmeticExtension, L1_ANCHORS


@dataclass(frozen=True, kw_only=True)
class CalibrationConfig(SamplingConfig):
    seed: int = 94
    panel: tuple[BenchmarkSelection, ...] = DEFAULT_PANEL
    # The original pilot used this fixed panel of integer-answer L1 questions.
    l1_ids: tuple[int, ...] = L1_ANCHORS
    panel_size: int = 12
    operation_counts: tuple[int, ...] = ArithmeticExtension.pilot_sizes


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


def calibrate(config: CalibrationConfig, samples: list[LengthSample]) -> CalibrationResult:
    l5_ids, l5_target = select_panel(samples, "L5", config.panel_size)
    hmmt_ids, hmmt_target = select_panel(samples, "HMMT", config.panel_size)
    pilot_samples = [sample for sample in samples if sample.group == "L1"]
    pilot_lengths = pilot_medians(pilot_samples, config.operation_counts)
    return CalibrationResult(
        l1_ids=list(config.l1_ids),
        l5_ids=l5_ids,
        hmmt_ids=hmmt_ids,
        short_operations=round(interpolate_size(l5_target, pilot_lengths)),
        long_operations=round(interpolate_size(hmmt_target, pilot_lengths)),
        l5_target=l5_target,
        hmmt_target=hmmt_target,
        pilot_lengths=pilot_lengths,
        samples=samples,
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

    natural_jobs = [
        LengthJob(panel[index][0], panel[index][1], extension_size=0, draw=draw, seed=rng.getrandbits(30))
        for index in sorted(candidate_ids) for draw in range(3)
    ]
    pilot_jobs = [
        LengthJob("L1", extend_arithmetic(panel[index][1], operations), operations, 0, rng.getrandbits(30))
        for operations in config.operation_counts for index in config.l1_ids
    ]
    samples = await sample_lengths(config, natural_jobs + pilot_jobs, replay=inputs.replay)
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
