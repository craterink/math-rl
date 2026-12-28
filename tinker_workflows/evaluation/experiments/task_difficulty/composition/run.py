"""Measure reasoning and answer recovery on the calibrated composition groups."""
import argparse
import asyncio
from dataclasses import asdict, dataclass

from tinker_workflows.experiments.experiment import Prequels, ReproducibleExperiment
from tinker_workflows.model_registry import MODEL_PROFILES

from ..compute_matching.configs import InterruptionProbeConfig
from ..compute_matching.probes import evaluate_groups
from ..compute_matching.schema import InterruptionProbeResult
from .calibration import CALIBRATION_STAGE
from .problems import compose, composition_sources
from .schema import CompositionCalibration, calibration_path, results_path


@dataclass(frozen=True, kw_only=True)
class CompositionRunConfig(InterruptionProbeConfig):
    dataset: str
    target_group: str


@dataclass(frozen=True)
class CompositionInputs:
    config: CompositionRunConfig
    calibration: CompositionCalibration


class CompositionExperiment(ReproducibleExperiment[CompositionRunConfig, InterruptionProbeResult, CompositionInputs]):
    name = "composition"
    result_type = InterruptionProbeResult

    def __init__(self, *, replay: bool = False):
        self.replay = replay

    def load_prequels(self, config: CompositionRunConfig, prequels: Prequels) -> CompositionInputs:
        source = calibration_path(config.model, config.dataset, config.target_group)
        (calibration,) = prequels.load(CALIBRATION_STAGE, source)
        if (calibration.dataset, calibration.target_group) != (config.dataset, config.target_group):
            raise ValueError("Calibration record does not match the requested dataset and target")
        return CompositionInputs(config, calibration)

    async def execute(self, inputs: CompositionInputs, seed: int) -> list[InterruptionProbeResult]:
        config, calibration = inputs.config, inputs.calibration
        sources = composition_sources(config.dataset)
        groups = []
        for components, size in zip(calibration.study_components, calibration.study_sizes, strict=True):
            if not 1 <= size <= len(components):
                raise ValueError(f"Invalid calibrated size {size} for source IDs {components}")
            group = [sources[index] for index in components[:size]]
            groups.append(("Original", 1, group[0]))
            groups.append(("Composition", size, compose(group)))
        return await evaluate_groups(config, groups, seed, replay=self.replay)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_PROFILES, default="inkling")
    parser.add_argument("--dataset", choices=("math500", "gsm8k"), required=True)
    parser.add_argument("--target", choices=("L5", "HMMT"), default="L5")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    config = CompositionRunConfig(model=args.model, dataset=args.dataset, target_group=args.target)
    await CompositionExperiment(replay=args.replay).run(
        config, results_path(config.model, config.dataset, config.target_group), seed=config.seed,
        configuration=asdict(config),
    )


if __name__ == "__main__":
    asyncio.run(main())
