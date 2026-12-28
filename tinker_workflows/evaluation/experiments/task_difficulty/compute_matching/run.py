"""Evaluate the saved panels at one fixed K per extension."""
import argparse
import asyncio
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from tinker_workflows.data.benchmarks import load_benchmark
from tinker_workflows.data.problem import FreeResponseProblem
from tinker_workflows.experiments.experiment import Prequels, ReproducibleExperiment
from tinker_workflows.model_registry import MODEL_PROFILES

from ..panel import HMMT_INDEX_OFFSET
from .calibrate import CALIBRATION_STAGE, Calibration, study_directory
from .configs import InterruptionProbeConfig
from .extensions import ProblemExtension, load_extensions
from .probes import evaluate_groups
from .references import ReferencePanel
from .schema import InterruptionProbeResult

Group = tuple[str, int, FreeResponseProblem]


def reference_group(panel: ReferencePanel) -> list[Group]:
    dataset, offset = {"L5": ("math500", 0), "HMMT": ("hmmt_feb2026", HMMT_INDEX_OFFSET)}[panel.group]
    sources = {p.eval_index + offset: p for p in load_benchmark(dataset) if isinstance(p, FreeResponseProblem)}
    return [(panel.group, 0, replace(sources[i], eval_index=i)) for i in panel.ids]


def study_groups(calibration: Calibration, extensions: dict[str, ProblemExtension]) -> list[Group]:
    # Both MATH extensions share the original L1 baseline.
    originals: dict[tuple[str, int], Group] = {}
    extended = []
    for name, arm in calibration.arms.items():
        extension = extensions[name]
        for row in arm.pilot.rows:
            original = extension.extend(row, extension.original_size)
            originals.setdefault((extension.baseline, original.eval_index),
                                 (extension.baseline, extension.original_size, original))
            extended.append((name, arm.k, extension.extend(row, arm.k)))
    return [*reference_group(calibration.reference), *originals.values(), *extended]


@dataclass(frozen=True, kw_only=True)
class StudyConfig(InterruptionProbeConfig):
    target: str = "L5"


@dataclass(frozen=True)
class StudyInputs:
    config: StudyConfig
    calibration: Calibration


class LengthMatchedExperiment(ReproducibleExperiment[StudyConfig, InterruptionProbeResult, StudyInputs]):
    name = "length_matched_study"
    result_type = InterruptionProbeResult

    def __init__(self, *, replay: bool = False):
        self.replay = replay

    def load_prequels(self, config: StudyConfig, prequels: Prequels) -> StudyInputs:
        source = study_directory(config.model, config.target) / "calibration.jsonl"
        (calibration,) = prequels.load(CALIBRATION_STAGE, source)
        if calibration.reference.group != config.target:
            raise ValueError("Calibration target does not match the study")
        return StudyInputs(config, calibration)

    @classmethod
    def generate_artifacts(cls, results: list[InterruptionProbeResult], output_dir: Path) -> None:
        from .plot import plot

        plot(results, output_dir)

    async def execute(self, inputs: StudyInputs, seed: int) -> list[InterruptionProbeResult]:
        if seed != inputs.calibration.seed:
            raise ValueError("Use the same root seed for calibration and study")
        groups = study_groups(inputs.calibration, load_extensions())
        return await evaluate_groups(inputs.config, groups, inputs.calibration.study_seed, replay=self.replay)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_PROFILES, default="inkling")
    parser.add_argument("--target", choices=("L5", "HMMT"), default="L5")
    parser.add_argument("--seed", type=int, default=94)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    config = StudyConfig(model=args.model, target=args.target, seed=args.seed)
    await LengthMatchedExperiment(replay=args.replay).run(
        config, study_directory(config.model, config.target) / "results.jsonl",
        seed=config.seed, configuration=asdict(config),
    )


if __name__ == "__main__":
    asyncio.run(main())
