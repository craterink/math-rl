"""Measure reasoning and answer recovery on the calibrated composition groups."""
import argparse
import asyncio
from dataclasses import asdict, dataclass

from tinker_workflows.experiments.experiment import ReproducibleExperiment
from tinker_workflows.experiments.results import load_results
from tinker_workflows.model_registry import MODEL_PROFILES

from ..compute_matching.configs import InterruptionProbeConfig
from ..compute_matching.probes import evaluate_groups
from ..compute_matching.schema import InterruptionProbeResult
from .problems import compose, composition_sources
from .schema import CompositionCalibration, calibration_path, results_path


@dataclass(frozen=True, kw_only=True)
class CompositionRunConfig(InterruptionProbeConfig):
    dataset: str
    target_group: str
    components: tuple[tuple[int, ...], ...]
    sizes: tuple[int, ...]


class CompositionExperiment(ReproducibleExperiment[CompositionRunConfig, InterruptionProbeResult]):
    name = "composition"
    result_type = InterruptionProbeResult

    def __init__(self, *, replay: bool = False):
        self.replay = replay

    async def execute(self, config: CompositionRunConfig, seed: int) -> list[InterruptionProbeResult]:
        sources = composition_sources(config.dataset)
        groups = []
        for components, size in zip(config.components, config.sizes, strict=True):
            if not 1 <= size <= len(components):
                raise ValueError(f"Invalid calibrated size {size} for source IDs {components}")
            group = [sources[index] for index in components]
            groups.append(("Original", 1, compose(group[:1])))
            groups.append(("Composition", size, compose(group[:size])))
        return await evaluate_groups(config, groups, seed, replay=self.replay)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_PROFILES, default="inkling")
    parser.add_argument("--dataset", choices=("math500", "gsm8k"), required=True)
    parser.add_argument("--target", choices=("L5", "HMMT"), default="L5")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    source = calibration_path(args.model, args.dataset, args.target)
    (calibration,) = load_results(source, CompositionCalibration)
    if (calibration.dataset, calibration.target_group) != (args.dataset, args.target):
        raise ValueError("Calibration record does not match the requested dataset and target")
    config = CompositionRunConfig(
        model=args.model, dataset=args.dataset, target_group=args.target,
        components=tuple(map(tuple, calibration.study_components)), sizes=tuple(calibration.study_sizes),
    )
    await CompositionExperiment(replay=args.replay).run(
        config, results_path(config.model, config.dataset, config.target_group), seed=config.seed,
        configuration={**asdict(config), "calibration": str(source)},
    )


if __name__ == "__main__":
    asyncio.run(main())
