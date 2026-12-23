"""Calibrate composition size against the same natural reference as arithmetic extensions."""
import argparse
import asyncio
from dataclasses import asdict, dataclass
from random import Random
from math import floor, ceil

from tinker_workflows.experiments.results import load_results
from tinker_workflows.experiments.stages import ExperimentStage
from tinker_workflows.model_registry import MODEL_PROFILES

from ..arithmetic_extension.calibration import CalibrationResult
from ..arithmetic_extension.schema import calibration_path as reference_path
from ..compute_matching.calibration import interpolate_size, pilot_medians
from ..compute_matching.configs import SamplingConfig
from ..compute_matching.sampling import LengthJob, sample_lengths
from .problems import compose, composition_sources, gsm8k_panels, math_panel
from .schema import CompositionCalibration, calibration_path


@dataclass(frozen=True, kw_only=True)
class CompositionConfig(SamplingConfig):
    dataset: str = "math500"
    target_group: str = "L5"
    pilot_sizes: tuple[int, ...] = tuple(range(1, 13))
    pilot_count: int = 8
    study_count: int = 12
    panel_seed: int = 94
    pilot_seed: int = 4020000
    mix_sizes: bool = True


@dataclass(frozen=True)
class CalibrationInputs:
    config: CompositionConfig
    reference: CalibrationResult
    replay: bool = False


def allocate_sizes(size: float, count: int, seed: int, *, mix_sizes: bool) -> list[int]:
    """Allocate adjacent integer sizes before observing study completions."""
    if not mix_sizes:
        return [round(size)] * count
    low, high = floor(size), ceil(size)
    larger = round(count * (size - low))
    result = [low] * (count - larger) + [high] * larger
    Random(seed).shuffle(result)
    return result


async def execute_calibration(inputs: CalibrationInputs, seed: int) -> list[CompositionCalibration]:
    config, reference = inputs.config, inputs.reference
    sources = composition_sources(config.dataset)
    width = max(config.pilot_sizes)
    if config.dataset == "math500":
        study = math_panel(sources, reference.l1_ids, width=width, seed=config.panel_seed)
        pilot = study[:config.pilot_count]
    elif config.dataset == "gsm8k":
        pilot, study = gsm8k_panels(sources, width=width, pilot_count=config.pilot_count,
                                   study_count=config.study_count, seed=config.panel_seed)
    else:
        raise ValueError(f"Unknown composition dataset {config.dataset!r}")
    target = {"L5": reference.l5_target, "HMMT": reference.hmmt_target}[config.target_group]
    jobs = [
        LengthJob("pilot", compose([sources[index] for index in components[:size]], config.dataset),
                  size, 0, seed + components[0])
        for components in pilot for size in config.pilot_sizes
    ]
    samples = await sample_lengths(config, jobs, replay=inputs.replay)
    lengths = pilot_medians(samples, config.pilot_sizes)
    size = interpolate_size(target, lengths)
    return [CompositionCalibration(
        dataset=config.dataset, target_group=config.target_group, target_length=target,
        pilot_components=pilot, study_components=study, pilot_lengths=lengths,
        study_sizes=allocate_sizes(size, len(study), config.panel_seed, mix_sizes=config.mix_sizes),
        samples=samples,
    )]


CALIBRATION_STAGE = ExperimentStage("composition_calibration", CompositionCalibration, execute_calibration)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_PROFILES, default="inkling")
    parser.add_argument("--dataset", choices=("math500", "gsm8k"), required=True)
    parser.add_argument("--target", choices=("L5", "HMMT"), default="L5")
    parser.add_argument("--pilot-sizes", nargs="+", type=int, default=list(range(1, 13)))
    parser.add_argument("--fixed-size", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if min(args.pilot_sizes) < 1 or len(set(args.pilot_sizes)) < 2:
        parser.error("Provide at least two distinct positive pilot sizes")
    config = CompositionConfig(model=args.model, dataset=args.dataset, target_group=args.target,
                               pilot_sizes=tuple(sorted(set(args.pilot_sizes))), mix_sizes=not args.fixed_size)
    source = reference_path(config.model)
    (reference,) = load_results(source, CalibrationResult)
    await CALIBRATION_STAGE.run(
        CalibrationInputs(config, reference, args.replay), calibration_path(config.model, config.dataset, config.target_group),
        seed=config.pilot_seed, configuration={**asdict(config), "reference": str(source)},
    )


if __name__ == "__main__":
    asyncio.run(main())
